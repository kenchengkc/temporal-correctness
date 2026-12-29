use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use revision_index::bounds::{BoundedRevision, Claim, Interval, Status, audit};

type Row = (String, String, u64, i64, i64, i64, Option<i64>, bool);
type Probe = (String, i64, i64, Option<(String, u64)>);

#[pyfunction]
pub fn audit_bounds(
    py: Python<'_>,
    rows: Vec<Row>,
    probes: Vec<Probe>,
) -> PyResult<Vec<(&'static str, usize, bool)>> {
    py.detach(|| {
        let history: Vec<_> = rows
            .iter()
            .map(
                |(entity, event_id, revision, event_time, earliest, latest, value, deleted)| {
                    BoundedRevision {
                        entity,
                        event_id,
                        revision: *revision,
                        event_time: *event_time,
                        available_at: Interval {
                            earliest: *earliest,
                            latest: *latest,
                        },
                        value: *value,
                        deleted: *deleted,
                    }
                },
            )
            .collect();
        let claims: Vec<_> = probes
            .iter()
            .map(|(entity, event_cutoff, known_at, used)| Claim {
                entity,
                event_cutoff: *event_cutoff,
                known_at: *known_at,
                used: used.as_ref().map(|(id, rev)| (id.as_str(), *rev)),
            })
            .collect();
        let results = audit(&history, &claims).map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok(results
            .into_iter()
            .map(|a| {
                let status = match a.status {
                    Status::Certain => "certain",
                    Status::Ambiguous => "ambiguous",
                    Status::Impossible => "impossible",
                };
                (status, a.possible_rows, a.no_match_possible)
            })
            .collect())
    })
}
