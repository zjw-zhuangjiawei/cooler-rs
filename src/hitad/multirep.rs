//! TADLib hitad `MultiReps` + `repAligner` (domain-level consensus across
//! biological replicates), ported from `tadlib/hitad/chromLev.py`.

use std::collections::{BTreeMap, BTreeSet};

use crate::domaincaller::aligner::{
    hier_format, search, AlignKey, BoundSet, Cache, Container, Domain, DomainAligner, DomainSet,
    Node, NodeBounds, Region,
};

use super::Chrom;

/// TADLib `MultiReps.callDomain`.
pub(crate) fn call_domain(
    chrom: &str,
    res: u64,
    reps: &BTreeMap<String, Chrom>,
    order: &[String],
) -> Vec<Domain> {
    let labels: Vec<String> = order
        .iter()
        .filter(|label| reps.contains_key(*label))
        .cloned()
        .collect();
    if labels.is_empty() {
        return Vec::new();
    }
    let res_usize = res as usize;
    let mut tl = get_domain_list(chrom, res, &reps[&labels[0]].hier_domains);
    let mut tg = DomainSet::new(&labels[0], &tl, res_usize);
    let mut gapbins: BTreeSet<usize> = BTreeSet::new();
    for rep in reps.values() {
        gapbins.extend(rep.gapbins.iter().copied());
    }
    for label in &labels[1..] {
        let ql = get_domain_list(chrom, res, &reps[label].hier_domains);
        let qy = DomainSet::new(label, &ql, res_usize);
        let raw = reproducible(&tg, &qy);
        tl = interp(&raw, res_usize, &gapbins);
        tg = DomainSet::new("mtg", &tl, res_usize);
    }
    let mut pool: BTreeSet<Region> = BTreeSet::new();
    correct_domain_tree(&tg.domains, &mut pool, None, None, None, res_usize);
    hier_format(&pool.into_iter().collect::<Vec<_>>())
}

/// TADLib `MultiReps.getDomainList` (domains >= 3*res).
fn get_domain_list(
    chrom: &str,
    res: u64,
    byregion: &BTreeMap<(usize, usize), Vec<[f64; 4]>>,
) -> Vec<Domain> {
    let mut domainlist = Vec::new();
    for region in byregion.values() {
        for d in region {
            if d[1] - d[0] >= 3.0 * res as f64 {
                domainlist.push((
                    chrom.to_string(),
                    d[0] as usize,
                    d[1] as usize,
                    d[3] as usize,
                ));
            }
        }
    }
    domainlist
}

/// TADLib `MultiReps._interp`: fill holes between consecutive bounds when the
/// gap is < 20% covered by gap bins of any replicate.
fn interp(rawlist: &[Domain], res: usize, gapbins: &BTreeSet<usize>) -> Vec<Domain> {
    let bo = BoundSet::new("pse", rawlist, res);
    let mut known: BTreeSet<Region> = BTreeSet::new();
    let mut newlist: Vec<Region> = Vec::new();
    for d in rawlist {
        known.insert((d.0.clone(), d.1, d.2));
        newlist.push((d.0.clone(), d.1, d.2));
    }
    for w in bo.bounds.windows(2) {
        let (a, b) = (&w[0], &w[1]);
        if b.0 != a.0 {
            continue;
        }
        let td = (a.0.clone(), a.1, b.1);
        if td.2.saturating_sub(td.1) < 3 * res {
            continue;
        }
        let n = (td.2 - td.1).div_ceil(res);
        let mut gap = 0usize;
        for k in 0..n {
            if gapbins.contains(&(td.1 + k * res)) {
                gap += 1;
            }
        }
        if n > 0 && (gap as f64) / (n as f64) >= 0.2 {
            continue;
        }
        if !known.contains(&td) {
            newlist.push(td);
        }
    }
    hier_format(&newlist)
}

/// TADLib `MultiReps.reproducible`.
fn reproducible(tg: &DomainSet, qy: &DomainSet) -> Vec<Domain> {
    let work = DomainAligner::new(Vec::new());
    let tcache = work.rep_align(tg, qy);
    let qcache = work.rep_align(qy, tg);
    let mut source: BTreeSet<(Region, Region)> = BTreeSet::new();
    let tbase = customize(&tcache, &qcache, tg, qy, &mut source);
    let qbase = customize(&qcache, &tcache, qy, tg, &mut source);
    let mut pool: BTreeSet<Region> = BTreeSet::new();
    extract(&tbase, &mut pool, tg, tg.res);
    extract(&qbase, &mut pool, qy, qy.res);
    hier_format(&pool.into_iter().collect::<Vec<_>>())
}

/// TADLib `MultiReps._customize`.
fn customize(
    cache: &Cache,
    ref_cache: &Cache,
    tg: &DomainSet,
    qy: &DomainSet,
    source: &mut BTreeSet<(Region, Region)>,
) -> Cache {
    let mut tcore: Cache = BTreeMap::new();
    let mut added: Vec<(Region, Region)> = Vec::new();
    for (k, target) in cache {
        let sk = (k.1.clone(), k.0.clone());
        let Some(hit) = ref_cache.get(&sk) else {
            continue;
        };
        if source.contains(&sk) {
            continue;
        }
        let (tl0, ql0) = &target.info;
        if tl0.len() == 1 && ql0.len() > 1 {
            // wait for reverse alignment
            continue;
        }
        let target = correct_pairs(target, hit, tg, qy);
        let mut out = Container::new(target.info.clone());
        for (_, entries) in &target.levels.entries {
            for (p, cont) in entries {
                let tl = &cont.info.0;
                let ql = &cont.info.1;
                let tlvs: BTreeSet<usize> = tl.iter().map(|d| d.3).collect();
                if cont.label != 0 && (tl.len() == 1 || ql.len() == 1) {
                    let mlv = *tlvs.iter().min().unwrap();
                    if mlv == 0 && tl.len() > 1 {
                        for d in tl {
                            let nk = AlignKey {
                                left: (d.0.clone(), d.1, d.2),
                                right: None,
                            };
                            out.levels.insert_entry(
                                d.3,
                                nk,
                                Container::new((vec![d.clone()], Vec::new())),
                            );
                        }
                    } else {
                        out.levels.insert_entry(
                            mlv,
                            p.clone(),
                            Container::new((tl.clone(), ql.clone())),
                        );
                    }
                } else {
                    for d in tl {
                        let nk = AlignKey {
                            left: (d.0.clone(), d.1, d.2),
                            right: None,
                        };
                        out.levels.insert_entry(
                            d.3,
                            nk,
                            Container::new((vec![d.clone()], Vec::new())),
                        );
                    }
                }
            }
        }
        tcore.insert(k.clone(), out);
        added.push(k.clone());
    }
    source.extend(added);
    tcore
}

/// TADLib `MultiReps._correct_pairs`.
fn correct_pairs(
    forward: &Container,
    backward: &Container,
    tg: &DomainSet,
    qy: &DomainSet,
) -> Container {
    let mut pool = forward.clone();
    correct_core(forward, backward, &mut pool, tg, qy, true);
    correct_core(backward, forward, &mut pool, qy, tg, false);
    pool
}

/// TADLib `MultiReps._correct_core`.
fn correct_core(
    forward: &Container,
    backward: &Container,
    pool: &mut Container,
    tg: &DomainSet,
    qy: &DomainSet,
    me: bool,
) {
    for (lv, entries) in &forward.levels.entries {
        for (p, entry) in entries {
            let (mut tl, mut ql) = entry.info.clone();
            tl.sort();
            ql.sort();
            let tcheck = is_compatible(&tl, tg);
            let qcheck = is_compatible(&ql, qy);
            if !tcheck || !qcheck {
                if me {
                    pool.levels
                        .insert_entry(*lv, p.clone(), Container::with_label((tl, ql), 0));
                }
                continue;
            }
            if search(backward, p) {
                if me {
                    pool.levels
                        .insert_entry(*lv, p.clone(), Container::with_label((tl, ql), 1));
                }
                continue;
            }
            let mlv = tl.iter().map(|d| d.3).min().unwrap();
            if mlv == 0 && me {
                pool.levels
                    .insert_entry(*lv, p.clone(), Container::with_label((tl, ql), 0));
                continue;
            }
            if ql.is_empty() {
                if me {
                    pool.levels
                        .insert_entry(*lv, p.clone(), Container::with_label((tl, ql), 0));
                }
                continue;
            }
            let ck = (ql[0].1, ql[ql.len() - 1].2);
            let mut valid = true;
            'outer: for (_, bentries) in &backward.levels.entries {
                for (bp, _) in bentries {
                    let (q0, q1) = (bp.left.1, bp.left.2);
                    if (ck.0 < q0 && q0 < ck.1 && q1 > ck.1)
                        || (ck.0 < q1 && q1 < ck.1 && q0 < ck.0)
                    {
                        valid = false;
                        break 'outer;
                    }
                }
            }
            if valid {
                if me {
                    pool.levels
                        .insert_entry(*lv, p.clone(), Container::with_label((tl, ql), 1));
                } else {
                    let rev_mlv = ql.iter().map(|d| d.3).min().unwrap();
                    pool.levels.insert_entry(
                        rev_mlv,
                        p.reversed_pair(),
                        Container::with_label((ql.clone(), tl.clone()), 1),
                    );
                }
            } else if me {
                pool.levels
                    .insert_entry(*lv, p.clone(), Container::with_label((tl, ql), 0));
            }
        }
    }
}

/// TADLib `MultiReps._iscompatible`.
fn is_compatible(dlist: &[Domain], reference: &DomainSet) -> bool {
    if dlist.is_empty() {
        return true;
    }
    let mut dlist = dlist.to_vec();
    dlist.sort();
    let mut lvs = Vec::with_capacity(dlist.len() * 2);
    for d in &dlist {
        lvs.push(
            *reference
                .boundset
                .boundclass
                .get(&(d.0.clone(), d.1))
                .expect("is_compatible: start bound not in boundclass"),
        );
        lvs.push(
            *reference
                .boundset
                .boundclass
                .get(&(d.0.clone(), d.2))
                .expect("is_compatible: end bound not in boundclass"),
        );
    }
    if lvs.len() <= 2 {
        return true;
    }
    let inlv = *lvs[1..lvs.len() - 1].iter().min().unwrap();
    let blv = lvs[0].max(*lvs.last().unwrap());
    inlv >= blv
}

/// TADLib `MultiReps.intersect`.
fn intersect(d1: &Region, d2: &Region) -> Region {
    (d1.0.clone(), d1.1.max(d2.1), d1.2.min(d2.2))
}

/// TADLib `MultiReps._extract`.
fn extract(base: &Cache, pool: &mut BTreeSet<Region>, tg: &DomainSet, res: usize) {
    for (k, base_cont) in base {
        let (tl, ql) = &base_cont.info;
        let mut topobounds: BTreeMap<Domain, Box<Node>> = BTreeMap::new();
        if tl.len() == 1 && ql.len() == 1 {
            let d = tl[0].clone();
            let node = tg
                .domains
                .get(&d)
                .expect("extract: top domain missing from DomainSet")
                .clone();
            topobounds.insert(d.clone(), node);
            let newr = intersect(&k.0, &k.1);
            pool.insert(newr.clone());
            update_topo(&mut topobounds, Some(d), NodeBounds::Region(newr));
        } else {
            for d in tl {
                let node = tg
                    .domains
                    .get(d)
                    .expect("extract: top domain missing from DomainSet")
                    .clone();
                topobounds.insert(d.clone(), node);
                update_topo(&mut topobounds, Some(d.clone()), NodeBounds::Empty);
            }
        }
        for (_, entries) in &base_cont.levels.entries {
            for (t, cont) in entries {
                let (tl, ql) = &cont.info;
                let mut newr = if tl.len() == 1 && ql.is_empty() {
                    (tl[0].0.clone(), tl[0].1, tl[0].2)
                } else if (tl.len() == 1 && !ql.is_empty()) || (tl.len() > 1 && ql.len() == 1) {
                    let right = t
                        .right
                        .as_ref()
                        .expect("extract: pair key expected for multi-domain entry");
                    intersect(&t.left, right)
                } else {
                    continue;
                };
                let bounds = get_topo(&topobounds, &tl[0]).expect("extract: topobound is None");
                if let NodeBounds::Region(b) = &bounds {
                    if ql.is_empty() {
                        continue;
                    }
                    newr = intersect(&newr, b);
                }
                if newr.2.saturating_sub(newr.1) < 3 * res {
                    continue;
                }
                if matches!(bounds, NodeBounds::Empty) {
                    if tl.len() == 1 && ql.len() <= 1 {
                        pool.insert(newr.clone());
                        update_topo(
                            &mut topobounds,
                            Some(tl[0].clone()),
                            NodeBounds::Region(newr),
                        );
                    }
                } else {
                    pool.insert(newr.clone());
                    for d in tl {
                        update_topo(
                            &mut topobounds,
                            Some(d.clone()),
                            NodeBounds::Region(newr.clone()),
                        );
                    }
                }
            }
        }
    }
}

/// TADLib `MultiReps._getTopo`.
fn get_topo(topobounds: &BTreeMap<Domain, Box<Node>>, d: &Domain) -> Option<NodeBounds> {
    for (k, node) in topobounds {
        let bounds = if k == d {
            node.bounds.clone()
        } else {
            match get_topo(&node.children, d) {
                Some(b) => b,
                None => continue,
            }
        };
        if !matches!(bounds, NodeBounds::Unset) {
            return Some(bounds);
        }
    }
    None
}

/// TADLib `MultiReps._updateTopo`: find `d` and set its subtree bounds.
fn update_topo(
    topo: &mut BTreeMap<Domain, Box<Node>>,
    d: Option<Domain>,
    bounds: NodeBounds,
) -> Option<Domain> {
    let keys: Vec<Domain> = topo.keys().cloned().collect();
    let mut d = d;
    for k in keys {
        if let Some(cur) = d.clone() {
            if k == cur {
                let node = topo.get_mut(&k).unwrap();
                node.bounds = bounds.clone();
                update_topo(&mut node.children, None, bounds.clone());
                d = None;
                break;
            } else {
                let node = topo.get_mut(&k).unwrap();
                d = update_topo(&mut node.children, Some(cur), bounds.clone());
                if d.is_none() {
                    break;
                }
            }
        } else {
            let node = topo.get_mut(&k).unwrap();
            node.bounds = bounds.clone();
            update_topo(&mut node.children, None, bounds.clone());
        }
    }
    d
}

/// TADLib `MultiReps._correctDomainTree`.
fn correct_domain_tree(
    children: &BTreeMap<Domain, Box<Node>>,
    pool: &mut BTreeSet<Region>,
    cur: Option<&Domain>,
    ref_s: Option<usize>,
    ref_e: Option<usize>,
    res: usize,
) {
    for (d, node) in children {
        let (chrom, mut start, mut end, _) = (d.0.clone(), d.1, d.2, d.3);
        if let (Some(cur), Some(rs), Some(re)) = (cur, ref_s, ref_e) {
            if start <= cur.1 + 2 * res {
                start = rs;
            }
            if cur.2 <= end + 2 * res {
                end = re;
            }
        }
        pool.insert((chrom, start, end));
        correct_domain_tree(&node.children, pool, Some(d), Some(start), Some(end), res);
    }
}
