# Presentation Design System & Visual Storyboard

## Phase 1 — Mandatory Content Checklist
1. Problem overview (camera-trap & drone failure modes: empty bias, night IR, camouflage, occlusion, domain shift)
2. Project Poster (dedicated visual overview poster slide)
3. Dataset & controlled stress-test benchmark (312 clips, 3 sources, 4 synthetic degradations, grouped splits)
4. Baseline methodology & architecture (Real-Wild-VLM Qwen2.5-VL-7B + SA-FARI MegaDetectorV6/ByteTrack)
5. Baseline limitations & failure analysis (quantitative dev/test breakdowns + real annotated failure frames + root causes)
6. Proposed technical improvements & improved architecture (detector-first specialist + 5 targeted CV modules)
7. Comparative experimental results & trade-offs (clean vs. stress CIs, latency–accuracy Pareto, aerial regression)
8. Live demonstration walkthrough + before/after failing case evidence (Gradio offline & live modes)
9. Iteration plan, completed work status, mid-evaluation feedback, and required Forms (4, 5, 10, 13)
10. Key findings, remaining limitations, and repository deliverables

## Phase 2 & 3 — 15-Slide Visual Storyboard (16:9 Widescreen)

| # | Slide Title | Main Message | Dominant Visual | Layout | Animation / Transition |
|---|---|---|---|---|---|
| 1 | Wildlife Recognition Stress Test | Detector-first specialists double accuracy at 10.7x lower latency | Custom hero vector badge + 3 headline KPI pills | Cinematic dark hero | Fade transition + staggered KPI reveal |
| 2 | Wildlife Monitoring Breaks in the Wild | Four field hazards defeat standard full-frame VLMs | 2x2 Gestalt visual matrix (Night IR, Camouflage, Occlusion, Aerial) | 4-quadrant visual grid | Sequential quadrant entrance |
| 3 | Project Poster | Complete project synthesis at a glance | High-res vector poster (`project_poster.png` + `project_poster.svg` source) | Full-bleed poster frame | Morph / Fade |
| 4 | Dataset & Stress Benchmark | 312 grouped clips isolate real and synthetic degradations | Dark-theme category split bar + species shift chart | Split horizontal composition | Progressive chart reveal |
| 5 | Baseline Architecture | Real-Wild-VLM (10x768px) + parallel MegaDetector/ByteTrack | Editable native vector block diagram + flow connectors | Horizontal dual-track diagram | Packet-flow sequential node reveal |
| 6 | Baseline Failure Analysis | Plain Qwen hallucinates 100% empties; p1/p2 reject 58–75% animals | Dark-theme prompt trade-off & test category failure chart | Split visual + 3 stat callouts | Wipe bars + callout fade |
| 7 | Real Failure Frames from the Wild | Visual evidence explains detector misses and IR mislabeling | Real repository frames (`001.png`, `015.png`, `065.png`) with callouts | 3-panel annotated gallery | Progressive spotlight highlights |
| 8 | Improved Architecture | Decouple empty gating, viewpoint routing, and specialist ID | Color-coded editable 6-stage pipeline diagram | Horizontal modular pipeline | Stage-by-stage sequential activation |
| 9 | Targeted Engineering Modules | Each residual failure maps to an isolated, toggleable CV stage | 2x2 Failure-to-Module visual mapping grid | Symmetric 2x2 region layout | Paired cause-to-fix reveal |
| 10 | Comparative Results: Clean vs. Stress | SpeciesNet doubles strict accuracy (+23.9 pp) at 2.32 s/clip | Dark-theme grouped bar chart with paired 95% CIs + 10.7x badge | Dominant chart + hero KPI rail | Fade + KPI emphasis |
| 11 | Trade-Offs & Domain Boundaries | Camera-trap wins vs. aerial drop (33.3%) and reused-test caveat | Dark-theme log-latency vs. accuracy Pareto scatter | Asymmetric split (plot + domain pills) | Frontier trace reveal |
| 12 | Live Demonstration Walkthrough | Offline replay + live inference compare baseline vs. improved | 4-step workflow flow + Gradio 3-tab preview diagram | Horizontal 4-step user journey | Step-by-step highlight |
| 13 | Iteration Plan & Work Status | MVP, SpeciesNet audit, modules, demo, report done; MoLab GPU queued | 3-column Kanban / timeline graphic | Horizontal 3-phase roadmap | Left-to-right progress wipe |
| 14 | Governance: Feedback & Forms 4, 5, 10, 13 | Technical gates tracked alongside pending institutional forms | Structured status visual matrix (Technical vs. Admin Forms) | Clean 2-panel status board | Row-by-row reveal |
| 15 | Key Findings & Conclusion | Three verified takeaways and reproducible repository summary | 3 large typographic takeaways + GitHub repository card | Editorial closing layout | Clean fade |

## Phase 4 — Visual Design System
- **Canvas:** `#0B1120` (Deep Slate Navy), **Elevated Surface:** `#131C31`, **Border:** `#1E293B`
- **Typography:** `Segoe UI` (fallback `Arial`), Hero `38 pt Bold`, Slide Headline `24 pt Bold`, Section Labels `13 pt Bold`, Body/Tags `11 pt Regular` (never below `10 pt`).
- **Semantic Color Coding (Invariant Across All Slides & Diagrams):**
  - `#38BDF8` Cyan: Video Input / Frames / Dataset
  - `#818CF8` Indigo: MegaDetectorV6 + ByteTrack Localization
  - `#C084FC` Violet: VLM / Specialist Classifiers
  - `#34D399` Emerald: Verified Improvement / Improved Output
  - `#FBBF24` Amber: Stress Variants / Trade-Offs / Pending GPU Queue
  - `#FB7185` Coral: Baseline Failures / Regressions
