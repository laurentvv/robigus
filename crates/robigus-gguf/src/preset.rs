//! Parser for llama.cpp-style `models-preset.ini` (`[*]` defaults + per-model sections).
use std::collections::BTreeMap;

#[derive(Debug, Clone, Default)]
pub struct Presets {
    pub defaults: BTreeMap<String, String>,
    pub models: BTreeMap<String, BTreeMap<String, String>>,
}

impl Presets {
    pub fn parse(text: &str) -> Self {
        let mut p = Presets::default();
        let mut cur: Option<String> = None;
        for raw in text.lines() {
            let line = raw.trim();
            if line.is_empty() || line.starts_with(';') || line.starts_with('#') {
                continue;
            }
            if let Some(name) = line.strip_prefix('[').and_then(|l| l.strip_suffix(']')) {
                cur = Some(name.trim().to_string());
                if name.trim() != "*" {
                    p.models.entry(name.trim().to_string()).or_default();
                }
                continue;
            }
            if let (Some(sec), Some((k, v))) = (&cur, line.split_once('=')) {
                let (k, v) = (k.trim().to_string(), v.trim().to_string());
                if sec == "*" {
                    p.defaults.insert(k, v);
                } else {
                    p.models.get_mut(sec).unwrap().insert(k, v);
                }
            }
        }
        p
    }

    pub fn load(path: &std::path::Path) -> Self {
        std::fs::read_to_string(path).map(|t| Self::parse(&t)).unwrap_or_default()
    }

    /// One key for a model: its own section first, then `[*]` (no map clone, unlike `resolve`).
    pub fn get(&self, model: &str, key: &str) -> Option<&str> {
        self.models
            .get(model)
            .and_then(|m| m.get(key))
            .or_else(|| self.defaults.get(key))
            .map(String::as_str)
    }

    /// Sections that name their own file (`model = path`): llama-server's router presets, where the section name is the
    /// model id clients ask for.
    pub fn model_paths(&self) -> impl Iterator<Item = (&str, &std::path::Path)> {
        self.models
            .iter()
            .filter_map(|(id, m)| Some((id.as_str(), std::path::Path::new(m.get("model").or_else(|| m.get("m"))?))))
    }

    /// The context length asked for a model (`c` / `ctx-size`); 0 means the model's own, as in llama-server.
    pub fn ctx(&self, model: &str) -> Option<usize> {
        let own = |m: &BTreeMap<String, String>| m.get("c").or_else(|| m.get("ctx-size")).and_then(|v| v.parse::<usize>().ok());
        self.models
            .get(model)
            .and_then(own)
            .or_else(|| own(&self.defaults))
            .map(|c| if c == 0 { usize::MAX } else { c })
    }

    /// Defaults overlaid with the model's own section.
    pub fn resolve(&self, model: &str) -> BTreeMap<String, String> {
        let mut m = self.defaults.clone();
        if let Some(o) = self.models.get(model) {
            m.extend(o.clone());
        }
        m
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn merges_defaults() {
        let p = Presets::parse("version = 1\n[*]\nc = 65536\nfa = 1\n; note\n[Xing]\nc = 131072\nn-cpu-moe = 10\n");
        let r = p.resolve("Xing");
        assert_eq!(r["c"], "131072");
        assert_eq!(r["fa"], "1");
        assert_eq!(r["n-cpu-moe"], "10");
        assert_eq!(p.resolve("other")["c"], "65536");
        assert_eq!(p.get("Xing", "c"), Some("131072"));
        assert_eq!(p.get("Xing", "fa"), Some("1"));
        assert_eq!(p.get("other", "c"), Some("65536"));
        assert_eq!(p.get("other", "n-cpu-moe"), None);
    }
    #[test]
    fn router_sections_give_paths_and_contexts() {
        let p = Presets::parse("[*]\nc = 32768\n[a]\nmodel = D:/m/a.gguf\nc = 131072\n[b]\nmodel = b.gguf\n[c]\nc = 0\n");
        let paths: Vec<_> = p.model_paths().map(|(id, f)| (id, f.to_str().unwrap())).collect();
        assert_eq!(paths, [("a", "D:/m/a.gguf"), ("b", "b.gguf")]);
        assert_eq!((p.ctx("a"), p.ctx("b"), p.ctx("c")), (Some(131072), Some(32768), Some(usize::MAX)));
        assert_eq!(Presets::parse("[a]\nmodel = a.gguf\n").ctx("a"), None);
    }
    #[test]
    fn parses_real_preset() {
        let home = std::env::var("HOME").unwrap_or_default();
        let path = std::path::PathBuf::from(home).join("models/models-preset.ini");
        if !path.exists() {
            return;
        }
        let p = Presets::load(&path);
        // Only a preset that actually lists this model (the maintainer's) is checked.
        if p.models.contains_key("Xing4.0-29B-A4B-IQ3_M") {
            assert_eq!(p.resolve("Xing4.0-29B-A4B-IQ3_M")["n-cpu-moe"], "10");
            assert_eq!(p.defaults["sleep-idle-seconds"], "120");
        }
    }
}
