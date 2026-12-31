//! Standardized `experimental_uncertainty` (E_1) schema validator & loader for
//! `validation/literature/*.json`.

use serde_json::Value;

/// Validate optional top-level `experimental_uncertainty` block in a literature JSON.
pub fn validate_e1_block(data: &Value, filename: &str) -> Vec<String> {
    let Some(eu) = data.get("experimental_uncertainty") else {
        return Vec::new();
    };
    let prefix = if filename.is_empty() {
        String::new()
    } else {
        format!("{filename}: ")
    };
    let Some(eu_obj) = eu.as_object() else {
        return vec![format!(
            "{prefix}experimental_uncertainty must be a JSON object"
        )];
    };
    let mut problems = Vec::new();
    let schema_ok = eu_obj
        .get("schema")
        .and_then(|v| v.as_i64())
        .is_some_and(|s| s == 1);
    if !schema_ok {
        problems.push(format!(
            "{prefix}experimental_uncertainty.schema must be 1, got {:?}",
            eu_obj.get("schema")
        ));
    }
    let conf_ok = eu_obj
        .get("confidence_level")
        .and_then(|v| v.as_f64())
        .is_some_and(|c| c.is_finite() && (0.5..1.0).contains(&c));
    if !conf_ok {
        problems.push(format!(
            "{prefix}experimental_uncertainty.confidence_level must be in [0.5, 1.0), got {:?}",
            eu_obj.get("confidence_level")
        ));
    }
    let note_ok = eu_obj
        .get("source_note")
        .and_then(|v| v.as_str())
        .is_some_and(|s| !s.trim().is_empty());
    if !note_ok {
        problems.push(format!(
            "{prefix}experimental_uncertainty.source_note must be a non-empty string"
        ));
    }
    let Some(qs) = eu_obj.get("quantities").and_then(|v| v.as_object()) else {
        problems.push(format!(
            "{prefix}experimental_uncertainty.quantities must be a non-empty object"
        ));
        return problems;
    };
    if qs.is_empty() {
        problems.push(format!(
            "{prefix}experimental_uncertainty.quantities must be a non-empty object"
        ));
        return problems;
    }

    for (qname, qv) in qs {
        let Some(q) = qv.as_object() else {
            problems.push(format!(
                "{prefix}experimental_uncertainty.quantities.{qname} must be an object"
            ));
            continue;
        };
        let rel_keys = ["random_rel", "bias_rel", "combined_rel"];
        let abs_keys = ["random_abs", "bias_abs", "combined_abs"];
        let has_rel = rel_keys.iter().all(|k| q.contains_key(*k));
        let has_abs = abs_keys.iter().all(|k| q.contains_key(*k));
        if !(has_rel || has_abs) {
            problems.push(format!(
                "{prefix}experimental_uncertainty.quantities.{qname} must specify either (random_rel, bias_rel, combined_rel) or (random_abs, bias_abs, combined_abs)"
            ));
            continue;
        }
        for kind_keys in [rel_keys, abs_keys] {
            if !kind_keys.iter().all(|k| q.contains_key(*k)) {
                continue;
            }
            let vals: Vec<Option<f64>> = kind_keys
                .iter()
                .map(|k| q.get(*k).and_then(|v| v.as_f64()))
                .collect();
            if vals
                .iter()
                .any(|v| v.is_none_or(|x| !x.is_finite() || x < 0.0))
            {
                problems.push(format!(
                    "{prefix}experimental_uncertainty.quantities.{qname} values must be finite >= 0"
                ));
                continue;
            }
            let (r_v, b_v, c_v) = (vals[0].unwrap(), vals[1].unwrap(), vals[2].unwrap());
            let rss = r_v.hypot(b_v);
            if (c_v - rss).abs() > 1e-6_f64.max(0.05 * rss.max(1e-12)) {
                problems.push(format!(
                    "{prefix}experimental_uncertainty.quantities.{qname} combined ({c_v}) inconsistent with hypot(random={r_v}, bias={b_v})={rss:.5}"
                ));
            }
        }
        if let Some(nr) = q.get("n_replicates")
            && !nr.is_null()
        {
            let nr_ok = nr.as_i64().is_some_and(|n| n >= 1);
            if !nr_ok {
                problems.push(format!(
                    "{prefix}experimental_uncertainty.quantities.{qname}.n_replicates must be int >= 1 or null"
                ));
            }
        }
        let qnote_ok = q
            .get("source_note")
            .and_then(|v| v.as_str())
            .is_some_and(|s| !s.trim().is_empty());
        if !qnote_ok {
            problems.push(format!(
                "{prefix}experimental_uncertainty.quantities.{qname}.source_note must be a non-empty string"
            ));
        }
    }
    problems
}

pub fn load_e1_uncertainty(lit_data: &Value, quantity: &str) -> Option<Value> {
    lit_data
        .get("experimental_uncertainty")?
        .get("quantities")?
        .get(quantity)
        .filter(|v| v.is_object())
        .cloned()
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn validate_e1_block_accepts_valid_and_absent() {
        assert!(validate_e1_block(&json!({}), "empty.json").is_empty());
        let valid = json!({
            "experimental_uncertainty": {
                "schema": 1,
                "confidence_level": 0.95,
                "source_note": "ITTC 7.5-02-02-02",
                "quantities": {
                    "ct": {
                        "random_rel": 0.03,
                        "bias_rel": 0.04,
                        "combined_rel": 0.05,
                        "n_replicates": 5,
                        "source_note": "towing tank"
                    }
                }
            }
        });
        assert!(validate_e1_block(&valid, "ok.json").is_empty());
        assert_eq!(
            load_e1_uncertainty(&valid, "ct").unwrap()["combined_rel"],
            json!(0.05)
        );
        assert!(load_e1_uncertainty(&valid, "missing").is_none());
    }

    #[test]
    fn validate_e1_block_catches_invalid_fields_and_rss_mismatch() {
        let bad = json!({
            "experimental_uncertainty": {
                "schema": 2,
                "confidence_level": 1.0,
                "source_note": " ",
                "quantities": {
                    "ct": {
                        "random_rel": 0.03,
                        "bias_rel": 0.04,
                        "combined_rel": 0.20,
                        "n_replicates": 0,
                        "source_note": ""
                    },
                    "missing_kind": {
                        "source_note": "ok"
                    }
                }
            }
        });
        let probs = validate_e1_block(&bad, "bad.json").join("\n");
        for needle in [
            "schema must be 1",
            "confidence_level must be in [0.5, 1.0)",
            "source_note must be a non-empty string",
            "inconsistent with hypot",
            "n_replicates must be int >= 1",
            "must specify either",
        ] {
            assert!(probs.contains(needle), "missing `{needle}` in:\n{probs}");
        }
    }
}
