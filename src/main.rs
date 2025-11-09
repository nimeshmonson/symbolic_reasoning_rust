use anyhow::{Context, Result};
use clap::Parser;
use regex::Regex;
use serde::Deserialize;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs;

#[derive(Parser, Debug)]
#[command(version, about = "TOML-driven text expert system")]
struct Cli {
    /// Path to rules.toml
    #[arg(short, long, default_value = "rules.toml")]
    rules: String,

    /// The description text to classify (if omitted, read from STDIN)
    #[arg(short, long)]
    text: Option<String>,
}

#[derive(Debug, Deserialize)]
struct FeaturesCfg {
    rule: Vec<FeatureRule>,
}

#[derive(Debug, Deserialize)]
struct FeatureRule {
    name: String,
    #[serde(default)]
    any: Vec<String>,
    #[serde(default)]
    all: All,
    #[serde(default)]
    regex: Vec<String>,
    #[serde(default)]
    none_of: NoneOf,
}

/// `all` can be either:
/// - Flat: ["runny", "nose"]  (ALL of these must appear)
/// - Groups: [["runny","nose"], ["sniffly","nose"]] (ANY group where ALL terms appear)
#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum All{
    Flat(Vec<String>),
    Groups(Vec<Vec<String>>),
}

impl Default for All {
    fn default() -> Self { All::Flat(vec![]) }
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum NoneOf {
    /// Forbid if ANY of these single tokens/phrases appear
    Flat(Vec<String>),
    /// Forbid if ANY group is fully present (ALL terms in a group appear)
    Groups(Vec<Vec<String>>),
}
impl Default for NoneOf {
    fn default() -> Self { NoneOf::Flat(vec![]) }
}

#[derive(Debug, Deserialize)]
struct Rule {
    #[serde(default)]
    when: Vec<String>,
    #[serde(default, rename = "when_not")]
    unless: Vec<String>,
    then: String,
    #[serde(default = "default_score")]
    score: f32,
    #[serde(default)]
    explain: String,
    #[serde(default)]
    priority: i32,
}

fn default_score() -> f32 { 1.0 }

#[derive(Debug, Deserialize, Default)]
struct Defaults { 
    #[serde(default)]
    label: Option<String> 
}

#[derive(Debug, Deserialize)]
struct CfgRoot {
    features: FeaturesCfg,
    rules: Vec<Rule>,
    #[serde(default)]
    defaults: Defaults,
}

#[derive(Debug)]
struct TraceLine {
    label: String,
    score: f32,
    explain: String,
}

fn main() -> Result<()> {
    let cli = Cli::parse();

    let raw = fs::read_to_string(&cli.rules)
        .with_context(|| format!("Failed to read {}", cli.rules))?;
    let cfg: CfgRoot = toml::from_str(&raw).context("Invalid TOML in rules file")?;

    let text = match cli.text {
        Some(t) => t,
        None => {
            use std::io::{self, Read};
            let mut buf = String::new();
            io::stdin().read_to_string(&mut buf)?;
            buf
        }
    };

    let facts = extract_facts(&cfg.features, &text);
    let (label, scores, trace) = infer(&cfg.rules, &facts, cfg.defaults.label);

    // Output
    println!("== Classification: {} ==", label);
    println!("\nScores:");
    for (k, v) in scores.iter() {
        println!("  {:<12} {:>5.2}", k, v);
    }

    println!("\nFacts detected ({}): {:?}", facts.len(), facts);
    println!("\nRule trace:");
    for t in trace {
        println!("  +{:.2} -> {:<12} :: {}", t.score, t.label, t.explain);
    }

    Ok(())
}

fn extract_facts(cfg: &FeaturesCfg, text: &str) -> HashSet<String> {
    let hay = text.to_lowercase();
    let mut facts = HashSet::new();

    let mut regex_cache: HashMap<String, Vec<Regex>> = HashMap::new();

    for fr in &cfg.rule {
        // First: check `none` and skip early if violated
        let violates_none = match &fr.none_of {
            NoneOf::Flat(list) if !list.is_empty() => {
                list.iter().any(|k| hay.contains(&k.to_lowercase()))
            }
            NoneOf::Groups(groups) if !groups.is_empty() => {
                groups.iter().any(|group|
                    group.iter().all(|k| hay.contains(&k.to_lowercase()))
                )
            }
            _ => false,
        };
        if violates_none {
            continue; // forbidden ⇒ rule cannot match
        }

        let mut matched = false;

        // any: at least one keyword must appear
        if !fr.any.is_empty() {
            matched |= fr.any.iter().any(|k| hay.contains(&k.to_lowercase()));
        }

        // all: either flat ALL-of list, or ANY-of groups where each group is ALL-of
        match &fr.all {
            All::Flat(list) if !list.is_empty() => {
                matched |= list.iter().all(|k| hay.contains(&k.to_lowercase()));
            }
            All::Groups(groups) if !groups.is_empty() => {
                matched |= groups.iter().any(|group|
                    group.iter().all(|k| hay.contains(&k.to_lowercase()))
                );
            }
            _ => {}
        }

        // regex: any pattern match
        if !fr.regex.is_empty() {
            let regs = regex_cache.entry(fr.name.clone()).or_insert_with(|| {
                fr.regex
                    .iter()
                    .map(|r| Regex::new(r).unwrap_or_else(|_| Regex::new("a^").unwrap()))
                    .collect()
            });
            matched |= regs.iter().any(|re| re.is_match(&hay));
        }

        if matched {
            facts.insert(fr.name.clone());
        }
    }

    facts
}

fn infer(
    rules: &[Rule],
    facts: &HashSet<String>,
    default_label: Option<String>,
) -> (String, BTreeMap<String, f32>, Vec<TraceLine>) {
    let mut scores: BTreeMap<String, f32> = BTreeMap::new();
    let mut trace: Vec<TraceLine> = Vec::new();

    // Evaluate each rule once (simple forward chaining with closed world for features)
    for r in rules {
        let when_ok = r.when.is_empty() || r.when.iter().all(|w| facts.contains(w));
        let unless_ok = r.unless.is_empty() || r.unless.iter().all(|u| !facts.contains(u));
        if when_ok && unless_ok {
            *scores.entry(r.then.clone()).or_insert(0.0) += r.score;
            trace.push(TraceLine { 
                label: r.then.clone(), 
                score: r.score, 
                explain: r.explain.clone() 
            });
        }
    }

    // Build a helper index: max priority per label among fired rules
    let mut label_priority: HashMap<String, i32> = HashMap::new();
    for r in rules {
        let when_ok = r.when.is_empty() || r.when.iter().all(|w| facts.contains(w));
        let unless_ok = r.unless.is_empty() || r.unless.iter().all(|u| !facts.contains(u));
        
        if when_ok && unless_ok {
            label_priority
                .entry(r.then.clone())
                .and_modify(|p| *p = (*p).max(r.priority))
                .or_insert(r.priority);
        }
    }

    // Pick best label (score, then priority, then alphabetical for determinism)
    let best = scores
        .iter()
        .max_by(|a, b| {
            a.1.partial_cmp(b.1)
                .unwrap()
                .then_with(|| {
                    let a_prio = label_priority.get(a.0).copied().unwrap_or(0);
                    let b_prio = label_priority.get(b.0).copied().unwrap_or(0);
                    a_prio.cmp(&b_prio)
                })
                .then_with(|| a.0.cmp(b.0))
        })
        .map(|(k, _)| k.clone())
        .or(default_label)
        .unwrap_or_else(|| "unknown".to_string());

    (best, scores, trace)
}
