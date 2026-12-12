"""Fetch, cache, and format 100%-Crossref-verified BibTeX entries for the IEEE TVT paper."""
import html
import json
from pathlib import Path
import re
import time
import urllib.error
import urllib.parse
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
TVT_DIR = ROOT / "paper/TVT"
CACHE_PATH = TVT_DIR / "references_crossref_cache.json"
BIB_PATH = TVT_DIR / "references.bib"
CATALOG_PATH = TVT_DIR / "REFERENCES_VERIFIED.md"

HEADERS = {"User-Agent": "DeepSenseV2V-BibBuilder/1.0 (mailto:moazzem.research@gmail.com)"}

# Curated 46 DOI-backed primary publications + 2 verified non-DOI benchmark/manuscript references
CURATED_REFS = [
    # Theme 1: Datasets & Benchmarks
    dict(key="alkhateeb2023deepsense", theme="Datasets & Benchmarks", doi="10.1109/MCOM.006.2200730",
         note="Real-world multi-modal sensing & communications dataset platform (DeepSense 6G)."),
    dict(key="morais2025v2v", theme="Datasets & Benchmarks", doi="10.1109/TVT.2025.3578349",
         note="DeepSense-V2V dataset specification covering 60 GHz V2V Scenarios 36--39."),
    dict(key="alrabeiah2020viwi", theme="Datasets & Benchmarks", doi="10.1109/VTC2020-Spring48590.2020.9128579",
         note="ViWi vision-aided synthetic dataset framework for mmWave wireless research."),
    dict(key="deepsense2023challenge", theme="Datasets & Benchmarks", doi=None,
         manual=dict(
             entry_type="misc",
             authors=["{DeepSense 6G}"],
             title="Multi-modal {V2V} beam prediction challenge 2023",
             venue="DeepSense 6G Benchmark",
             year="2023",
             howpublished=r"\url{https://deepsense6g.net/beam_prediction_challenge_2023}",
             url="https://deepsense6g.net/beam_prediction_challenge_2023",
         ),
         note="Official V2V 256-beam challenge specification establishing power-loss evaluation."),

    # Theme 2: Foundational mmWave Physics, Beamwidth & Tracking
    dict(key="choi2016mmwave", theme="Foundational mmWave & Tracking", doi="10.1109/MCOM.2016.1600071CM",
         note="Seminal framing of sensor-assisted mmWave vehicular communications."),
    dict(key="va2016beamwidth", theme="Foundational mmWave & Tracking", doi="10.1109/TVT.2016.2622164",
         note="Relates directional beamwidth to spatial coherence vs. small-scale Doppler coherence."),
    dict(key="va2016tracking", theme="Foundational mmWave & Tracking", doi="10.1109/GLOBALSIP.2016.7905941",
         note="Foundational angular beam-tracking formulation for mobile mmWave channels."),
    dict(key="alkhateeb2014channel", theme="Foundational mmWave & Tracking", doi="10.1109/JSTSP.2014.2334278",
         note="Channel estimation and hybrid precoding baseline motivating fast beam alignment."),
    dict(key="giordani2018tutorial", theme="Foundational mmWave & Tracking", doi="10.1109/COMST.2018.2869411",
         note="3GPP NR mmWave beam-management tutorial covering sweep and refinement overhead."),
    dict(key="perfecto2017v2v", theme="Foundational mmWave & Tracking", doi="10.1109/JSAC.2017.2719998",
         note="Distributed V2V mmWave association and beam alignment under vehicular mobility."),
    dict(key="rappaport2019above100", theme="Foundational mmWave & Tracking", doi="10.1109/ACCESS.2019.2921522",
         note="Propagation and directional narrow-beam challenges above 100 GHz / 6G."),
    dict(key="giordani2020toward6g", theme="Foundational mmWave & Tracking", doi="10.1109/MCOM.001.1900411",
         note="Toward 6G vehicular connectivity and sensing-communication convergence."),

    # Theme 3: Position, GPS & Kinematic Beam Alignment
    dict(key="va2017fingerprinting", theme="Position & Kinematic Alignment", doi="10.1109/TVT.2017.2787627",
         note="Inverse multipath fingerprinting using vehicle position for fast beam shortlist lookup."),
    dict(key="alkhateeb2018coordinated", theme="Position & Kinematic Alignment", doi="10.1109/ACCESS.2018.2850226",
         note="Deep learning coordinated beamforming under high vehicular mobility."),
    dict(key="rezaie2020location", theme="Position & Kinematic Alignment", doi="10.1109/ICC40277.2020.9149272",
         note="Location- and orientation-aided 3D mmWave beam selection with deep networks."),
    dict(key="shaham2020ekf", theme="Position & Kinematic Alignment", doi="10.1109/ICCWorkshops49005.2020.9145366",
         note="Extended Kalman filter kinematic beam tracking for vehicular mmWave links."),
    dict(key="khosravi2022location", theme="Position & Kinematic Alignment", doi="10.1109/VTC2022-Spring54318.2022.9860534",
         note="Location-aided beamforming overhead analysis in mobile mmWave vehicular networks."),
    dict(key="morais2023position", theme="Position & Kinematic Alignment", doi="10.1109/ICC45041.2023.10278998",
         note="Empirical study on real-world DeepSense GPS beam prediction accuracy and limits."),
    dict(key="khan2023survey", theme="Position & Kinematic Alignment", doi="10.1109/ACCESS.2023.3242582",
         note="Comprehensive survey of ML-assisted mmWave and THz beam management."),

    # Theme 4: Vision, LiDAR, Radar & Multimodal V2V/V2I Fusion
    dict(key="alrabeiah2020cameras", theme="Vision & Multimodal Fusion", doi="10.1109/VTC2020-Spring48590.2020.9129369",
         note="Early camera-assisted mmWave beam and blockage prediction demonstration."),
    dict(key="charan2021handoff", theme="Vision & Multimodal Fusion", doi="10.1109/TVT.2021.3104219",
         note="Real-world vision-aided proactive handoff and blockage prediction in IEEE TVT."),
    dict(key="charan2022vision", theme="Vision & Multimodal Fusion", doi="10.1109/WCNC51071.2022.9771835",
         note="Vision-position multimodal fusion benchmark on real DeepSense datasets."),
    dict(key="zecchin2022lidar", theme="Vision & Multimodal Fusion", doi="10.1109/TVT.2022.3142513",
         note="LiDAR + position multimodal V2I beam selection with non-local CNNs."),
    dict(key="jiang2022lidar", theme="Vision & Multimodal Fusion", doi="10.1109/LWC.2022.3219409",
         note="LiDAR-aided future beam forecasting on real-world vehicular mmWave links."),
    dict(key="demirhan2022radar", theme="Vision & Multimodal Fusion", doi="10.1109/ICC45855.2022.9838438",
         note="Radar-aided proactive blockage prediction in real-world mmWave deployments."),
    dict(key="tian2023itu", theme="Vision & Multimodal Fusion", doi="10.52953/JWRA8095",
         note="ITU Challenge multimodal transformer benchmark for sensor-assisted beam prediction."),
    dict(key="fabiani2024asilomar", theme="Vision & Multimodal Fusion", doi="10.1109/IEEEConf60004.2024.10942842",
         note="Closest V2V comparator: dual-view camera + GPS shifted-window transformer fusion."),
    dict(key="mollah2025globecom", theme="Vision & Multimodal Fusion", doi="10.1109/GLOBECOM59602.2025.11432270",
         note="Transformer fusion across V2V Scenarios 36--39 (64-beam task, random 60/20/20 split)."),
    dict(key="ye2025radar", theme="Vision & Multimodal Fusion", doi="10.1109/OJCOMS.2025.3577193",
         note="Radar-LiDAR multimodal fusion for vehicular RF beam prediction."),
    dict(key="wang2026vlm", theme="Vision & Multimodal Fusion", doi="10.1109/TVT.2026.3663461",
         note="Vision-language model contrastive learning for multimodal beam prediction in IEEE TVT."),

    # Theme 5: Shortlist Probing, Power-Aware Selection & Cross-Scenario Shift
    dict(key="arnold2022beambench", theme="Shortlists, Overhead & Shift", doi=None,
         manual=dict(
             entry_type="misc",
             authors=["M. Arnold", "G. Charan", "U. Demirhan", "A. Alkhateeb", "M. Alloulah"],
             title="Analysis of multi-modal beam prediction under distribution shift",
             venue="Author-hosted manuscript (BeamBench)",
             year="2022",
             howpublished=r"\url{https://alloulah.github.io/docs/Arnold22_BeamBench.pdf}",
             url="https://alloulah.github.io/docs/Arnold22_BeamBench.pdf",
         ),
         note="Benchmarks multimodal beam prediction under cross-environment distribution shift."),
    dict(key="heng2022sitespecific", theme="Shortlists, Overhead & Shift", doi="10.1109/TWC.2022.3143121",
         note="Site-specific probing-beam learning minimizing received-power gap vs. exhaustive sweeps."),
    dict(key="heng2023gridfree", theme="Shortlists, Overhead & Shift", doi="10.1109/TWC.2023.3283475",
         note="Grid-free learned beam alignment reducing sensing and probing overhead."),
    dict(key="yang2023hierarchical", theme="Shortlists, Overhead & Shift", doi="10.1109/TWC.2023.3309327",
         note="Hierarchical ML beam alignment minimizing sequential beam-training overhead."),
    dict(key="heng2024magazine", theme="Shortlists, Overhead & Shift", doi="10.1109/MCOM.001.2300451",
         note="Site-specific 6G beam alignment perspective highlighting environment priors."),
    dict(key="wang2026pimrc", theme="Shortlists, Overhead & Shift", doi="10.1109/PIMRC69400.2026.11711825",
         note="Cross-environment beam prediction with power-informed pairwise ranking."),
    dict(key="huo2026pimrc", theme="Shortlists, Overhead & Shift", doi="10.1109/PIMRC69400.2026.11711703",
         note="Examines DeepSense V2V multimodal/LLM scaling and scenario-dependent robustness."),
    dict(key="gao2026clbp", theme="Shortlists, Overhead & Shift", doi="10.1109/TMC.2026.3674213",
         note="Cross-modal loss-tolerant V2V beam prediction (CLBP) under missing sensor inputs."),
    dict(key="charan2025multicandidate", theme="Shortlists, Overhead & Shift", doi="10.1109/TVT.2024.3506948",
         note="Multi-candidate real-world mmWave beam prediction in IEEE TVT."),
    dict(key="tian2026r2wm", theme="Shortlists, Overhead & Shift", doi="10.1109/TVT.2026.3757013",
         note="Long-horizon recursive reasoning wireless model (R2WM) for mmWave beam prediction in IEEE TVT."),
    dict(key="liu2026paqs", theme="Shortlists, Overhead & Shift", doi="10.1109/TVT.2026.3716318",
         note="Prediction-augmented QoS-aware vehicular mmWave scheduling (PAQS) in IEEE TVT."),
    dict(key="kumar2026bandit", theme="Shortlists, Overhead & Shift", doi="10.1109/TVT.2026.3667944",
         note="Actively adaptive bandit beam-tracking algorithms under non-stationary mmWave channels in IEEE TVT."),
    dict(key="liu2026beamworld", theme="Vision & Multimodal Fusion", doi="10.1109/LWC.2026.3704198",
         note="Trajectory-aware world model (BeamWorld) for vision-aided V2V beam prediction."),
    dict(key="peng2026cmgf", theme="Vision & Multimodal Fusion", doi="10.1109/TMC.2026.3742477",
         note="Cross-modal generative V2V beam-tracking framework (CMGF-V2V) in IEEE TMC."),
    dict(key="terui2024multipanel", theme="Shortlists, Overhead & Shift", doi="10.1109/VTC2024-Fall63153.2024.10757745",
         note="Multi-panel phased-array mmWave beamforming under vehicular mobility and blockage."),
    dict(key="ibanez2026geometry", theme="Shortlists, Overhead & Shift", doi="10.1109/EuCNC/6GSummit68295.2026.11577220",
         note="Geometry-driven candidate beam shortlist generation for overhead-efficient mmWave links."),
    dict(key="yoo2026conformal", theme="Shortlists, Overhead & Shift", doi="10.1109/TSP.2026.3650912",
         note="Context-dependent conformal risk calibration for set-valued wireless AI decisions."),
    dict(key="zecchin2025wcrc", theme="Shortlists, Overhead & Shift", doi="10.1109/ISIT63088.2025.11195484",
         note="Weighted conformal risk control under covariate shift for wireless reliability."),
]

ACRONYMS = [
    "DeepSense 6G", "DeepSense-V2V", "DeepSense", "CMGF-V2V", "BeamWorld", "R2WM", "PAQS",
    "V2V", "V2I", "V2X", "mmWave", "Mmwave", "6G", "5G", "QoS", "UAV", "RIS", "MISO", "AoA", "AI",
    "GPS", "LiDAR", "LIDAR", "ViWi", "MIMO", "3GPP", "NR", "RF", "THz", "ISAC", "VLM", "LLM", "3D",
    "CNNs", "CNN", "CLBP", "IoT",
]


def protect_acronyms(title: str) -> str:
    # Unescape HTML entities, normalize dashes/spaces, and escape & for LaTeX
    t = html.unescape(title)
    t = re.sub(r"\s+", " ", t.strip())
    t = t.replace("‐", "-").replace("–", "--").replace("—", "---")
    t = t.replace("&", r"\&")
    for acr in ACRONYMS:
        t = re.sub(rf"(?<![\{{A-Za-z0-9]){re.escape(acr)}(?![\}}A-Za-z0-9])", f"{{{acr}}}", t)
    return t


def clean_tex_field(val: str) -> str:
    return html.unescape(val).strip().replace("&", r"\&")


def fetch_crossref_with_backoff(doi: str) -> dict:
    url = f"https://api.crossref.org/works/{urllib.parse.quote(doi, safe='')}"
    delay = 1.2
    for attempt in range(6):
        req = urllib.request.Request(url, headers=HEADERS)
        try:
            with urllib.request.urlopen(req, timeout=20) as r:
                return json.loads(r.read().decode("utf-8"))["message"]
        except urllib.error.HTTPError as e:
            if e.code in (429, 500, 502, 503, 504) and attempt < 5:
                time.sleep(delay)
                delay *= 1.8
                continue
            raise
    raise RuntimeError(f"Failed Crossref lookup for {doi}")


def format_authors(msg: dict) -> str:
    parts = []
    for a in msg.get("author", []):
        given = (a.get("given") or "").strip()
        family = (a.get("family") or "").strip()
        if given and family:
            parts.append(f"{given} {family}")
        elif family or a.get("name"):
            parts.append(family or a["name"].strip())
    return " and ".join(parts)


def extract_year(msg: dict) -> str:
    for field in ("published-print", "published-online", "issued"):
        dp = (msg.get(field) or {}).get("date-parts")
        if dp and dp[0] and dp[0][0]:
            return str(dp[0][0])
    return ""


def build_bib_entry(spec: dict, meta: dict | None) -> tuple[str, dict]:
    key = spec["key"]
    if spec["doi"] is None:
        man = spec["manual"]
        author_str = " and ".join(man["authors"])
        lines = [
            f"@{man['entry_type']}{{{key},",
            f"  author       = {{{author_str}}},",
            f"  title        = {{{protect_acronyms(man['title'])}}},",
            f"  year         = {{{man['year']}}},",
            f"  howpublished = {{{man['howpublished']}}},",
            "}",
        ]
        summary = dict(
            key=key,
            theme=spec["theme"],
            authors=", ".join(man["authors"]),
            year=man["year"],
            venue=man["venue"],
            title=man["title"],
            link=man["url"],
            note=spec["note"],
            source="Primary URL",
        )
        return "\n".join(lines), summary

    cr_type = meta.get("type", "")
    is_conf = "proceedings" in cr_type or "conference" in cr_type
    etype = "inproceedings" if is_conf else "article"
    venue_raw = html.unescape(html.unescape((meta.get("container-title") or [""])[0])).strip()
    venue_tex = clean_tex_field(venue_raw)
    title = html.unescape(html.unescape((meta.get("title") or [""])[0])).strip()
    author_str = format_authors(meta)
    if key == "morais2023position":
        # Author spelling on the original manuscript, arXiv:2205.09054.
        author_str = author_str.replace("Arash Bchboodi", "Arash Behboodi")
    year = extract_year(meta)
    vol = (meta.get("volume") or "").strip()
    issue = (meta.get("issue") or "").strip()
    pages = (meta.get("page") or "").strip().replace("-", "--")
    while "----" in pages:
        pages = pages.replace("----", "--")
    doi = meta.get("DOI", spec["doi"])

    lines = [
        f"@{etype}{{{key},",
        f"  author    = {{{author_str}}},",
        f"  title     = {{{protect_acronyms(title)}}},",
        f"  {'booktitle' if is_conf else 'journal':9s} = {{{venue_tex}}},",
    ]
    if vol and not is_conf:
        lines.append(f"  volume    = {{{vol}}},")
    if issue and not is_conf:
        lines.append(f"  number    = {{{issue}}},")
    if pages:
        lines.append(f"  pages     = {{{pages}}},")
    lines.append(f"  year      = {{{year}}},")
    lines.append(f"  doi       = {{{doi}}},")
    lines.append("}")

    first_auth = (meta.get("author") or [{}])[0].get("family", "")
    n_auth = len(meta.get("author") or [])
    short_auth = f"{first_auth} et al." if n_auth > 1 else first_auth
    summary = dict(
        key=key,
        theme=spec["theme"],
        authors=short_auth,
        year=year,
        venue=venue_raw,
        title=title,
        link=f"https://doi.org/{doi}",
        note=spec["note"],
        source=f"Crossref `{doi}`",
    )
    return "\n".join(lines), summary


def main():
    cache = json.loads(CACHE_PATH.read_text(encoding="utf-8")) if CACHE_PATH.exists() else {}
    bib_chunks = []
    catalog_rows = []

    for i, spec in enumerate(CURATED_REFS, 1):
        doi = spec["doi"]
        meta = None
        if doi is not None:
            if doi not in cache:
                print(f"[{i}/{len(CURATED_REFS)}] Fetching Crossref: {doi}", flush=True)
                cache[doi] = fetch_crossref_with_backoff(doi)
                time.sleep(0.9)
            meta = cache[doi]
        bib_txt, row = build_bib_entry(spec, meta)
        bib_chunks.append(bib_txt)
        catalog_rows.append(row)

    CACHE_PATH.write_text(json.dumps(cache, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    BIB_PATH.write_text("\n\n".join(bib_chunks) + "\n", encoding="utf-8")

    md = [
        "# Verified Primary Bibliography Catalog (IEEE TVT)",
        "",
        f"Total verified entries in [references.bib](references.bib): **{len(catalog_rows)}** "
        f"(**{sum(1 for r in CURATED_REFS if r['doi'] is not None)}** publisher DOI records verified via Crossref API + "
        f"**{sum(1 for r in CURATED_REFS if r['doi'] is None)}** primary benchmark/preprint URLs). Zero unverified citations.",
        "",
        "| # | Key | Authors | Year | Venue | Verified Record | Role in Manuscript |",
        "|---:|---|---|---:|---|---|---|",
    ]
    for idx, r in enumerate(catalog_rows, 1):
        md.append(
            f"| {idx} | `{r['key']}` | {r['authors']} | {r['year']} | {r['venue']} | [Link]({r['link']}) | {r['note']} |"
        )
    CATALOG_PATH.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"Wrote {len(catalog_rows)} verified references to {BIB_PATH} and {CATALOG_PATH}")


if __name__ == "__main__":
    main()
