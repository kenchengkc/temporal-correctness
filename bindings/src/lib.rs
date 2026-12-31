//! Thin CPython boundary. Data validation that depends on input types or units
//! is performed by the public Python wrapper. Native builds own no Python objects.
mod bounds;
mod retrieval;
mod scan;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use revision_index::{
    BuildError, History, Revision, Timeline, Window, WindowError, aggregate_windows,
};
use std::collections::BTreeMap;

type Columns = (
    Vec<String>,
    Vec<String>,
    Vec<u64>,
    Vec<i64>,
    Vec<Option<i64>>,
    Vec<Option<i64>>,
    Vec<bool>,
);

fn revisions(columns: &Columns) -> PyResult<Vec<Revision<'_>>> {
    let (entities, ids, revisions, events, available, values, deleted) = columns;
    let n = entities.len();
    if [
        ids.len(),
        revisions.len(),
        events.len(),
        available.len(),
        values.len(),
        deleted.len(),
    ]
    .iter()
    .any(|&m| m != n)
    {
        return Err(PyValueError::new_err("column lengths differ"));
    }
    Ok((0..n)
        .map(|i| Revision {
            entity: &entities[i],
            event_id: &ids[i],
            revision: revisions[i],
            event_time: events[i],
            available_at: available[i],
            value: values[i],
            deleted: deleted[i],
        })
        .collect())
}

type WindowColumns = (Vec<u32>, Vec<u32>, Vec<Option<i128>>);

type Positions = (Vec<usize>, Vec<usize>);

// Source and query diagnostics always name positions in the caller's frames.
fn original_error(error: WindowError, positions: &Option<Positions>) -> WindowError {
    let Some((rows, probes)) = positions else {
        return error;
    };
    match error {
        WindowError::Reversed { query } => WindowError::Reversed {
            query: probes[query],
        },
        WindowError::Source(e) => WindowError::Source(match e {
            BuildError::EmptyId { row } => BuildError::EmptyId { row: rows[row] },
            BuildError::ChangedTime { first, other } => BuildError::ChangedTime {
                first: rows[first],
                other: rows[other],
            },
            BuildError::Conflict { first, other } => BuildError::Conflict {
                first: rows[first],
                other: rows[other],
            },
            other => other,
        }),
    }
}

#[pyfunction]
fn window_stats(
    py: Python<'_>,
    columns: Columns,
    entities: Vec<String>,
    starts: Vec<i64>,
    ends: Vec<i64>,
    known: Vec<i64>,
    positions: Option<Positions>,
) -> PyResult<WindowColumns> {
    let n = entities.len();
    if positions
        .as_ref()
        .is_some_and(|(r, q)| r.len() != columns.0.len() || q.len() != n)
    {
        return Err(PyValueError::new_err("position lengths differ"));
    }
    if starts.len() != n || ends.len() != n || known.len() != n {
        return Err(PyValueError::new_err("query column lengths differ"));
    }
    py.detach(|| {
        let rows = revisions(&columns)?;
        let probes: Vec<_> = (0..n)
            .map(|i| Window {
                entity: &entities[i],
                event_start: starts[i],
                event_cutoff: ends[i],
                known_at: known[i],
            })
            .collect();
        let results = aggregate_windows(&rows, &probes)
            .map_err(|e| PyValueError::new_err(original_error(e, &positions).to_string()))?;
        Ok(results
            .into_iter()
            .map(|r| (r.count, r.valid, r.sum))
            .collect())
    })
}

enum Index {
    Dual(History),
    Single(Timeline),
}

#[pyclass(frozen, module = "revision_index._native")]
struct Native(Index);

impl Native {
    fn get(&self, entity: &str, event: i64, known: i64) -> Option<usize> {
        match &self.0 {
            Index::Dual(h) => h.lookup(entity, event, known),
            Index::Single(t) => t.lookup(entity, event),
        }
    }
}

#[pymethods]
impl Native {
    #[new]
    fn new(py: Python<'_>, single: bool, columns: Columns) -> PyResult<Self> {
        py.detach(|| {
            let rows = revisions(&columns)?;
            let index = if single {
                Timeline::build(&rows).map(Index::Single)
            } else {
                History::build(&rows).map(Index::Dual)
            };
            index
                .map(Self)
                .map_err(|e| PyValueError::new_err(e.to_string()))
        })
    }

    fn lookup(&self, entity: &str, event: i64, known: i64) -> Option<usize> {
        self.get(entity, event, known)
    }

    fn nearest(
        &self,
        entity: &str,
        target: i64,
        event: i64,
        known: i64,
    ) -> PyResult<Option<usize>> {
        match &self.0 {
            Index::Dual(h) => Ok(h.nearest(entity, target, event, known)),
            Index::Single(_) => Err(PyValueError::new_err("nearest requires two clocks")),
        }
    }

    fn nearest_many(
        &self,
        py: Python<'_>,
        entities: Vec<String>,
        targets: Vec<i64>,
        events: Vec<i64>,
        known: Vec<i64>,
    ) -> PyResult<Vec<Option<usize>>> {
        let Index::Dual(history) = &self.0 else {
            return Err(PyValueError::new_err("nearest requires two clocks"));
        };
        let n = entities.len();
        if targets.len() != n || events.len() != n || known.len() != n {
            return Err(PyValueError::new_err("query column lengths differ"));
        }
        Ok(py.detach(|| {
            (0..n)
                .map(|i| history.nearest(&entities[i], targets[i], events[i], known[i]))
                .collect()
        }))
    }

    fn lookup_many(
        &self,
        py: Python<'_>,
        entities: Vec<String>,
        events: Vec<i64>,
        known: Option<Vec<i64>>,
    ) -> PyResult<Vec<Option<usize>>> {
        let cutoffs = known.as_deref().unwrap_or(&events);
        if entities.len() != events.len() || cutoffs.len() != events.len() {
            return Err(PyValueError::new_err("query column lengths differ"));
        }
        Ok(py.detach(|| {
            let probes = entities
                .iter()
                .zip(&events)
                .zip(cutoffs)
                .map(|((entity, &event), &at)| (entity.as_str(), event, at));
            match &self.0 {
                Index::Dual(h) => h.lookup_many(probes),
                Index::Single(t) => probes
                    .map(|(entity, event, _)| t.lookup(entity, event))
                    .collect(),
            }
        }))
    }

    fn unknown(&self, entity: &str) -> Vec<u32> {
        match &self.0 {
            Index::Dual(h) => h.unknown(entity),
            Index::Single(t) => t.unknown(entity),
        }
        .to_owned()
    }

    fn changes(&self, entity: &str) -> PyResult<Vec<(i64, Option<usize>)>> {
        match &self.0 {
            Index::Single(t) => Ok(t.changes(entity).collect()),
            Index::Dual(_) => Err(PyValueError::new_err("changes requires a single clock")),
        }
    }

    fn stats(&self) -> BTreeMap<&'static str, usize> {
        let s = match &self.0 {
            Index::Dual(h) => h.stats(),
            Index::Single(t) => t.stats(),
        };
        BTreeMap::from([
            ("entities", s.entities),
            ("events", s.events),
            ("versions", s.versions),
            ("nodes", s.nodes),
            ("unknown", s.unknown),
        ])
    }
}

#[pymodule]
fn _native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(retrieval::finite_vector, m)?)?;
    m.add_function(wrap_pyfunction!(window_stats, m)?)?;
    m.add_class::<Native>()?;
    m.add_function(wrap_pyfunction!(bounds::audit_bounds, m)?)?;
    m.add_class::<scan::Scanner>()?;
    m.add_class::<retrieval::ReadyTimes>()?;
    m.add_class::<retrieval::Vectors>()
}
