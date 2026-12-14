# Progress 3 engineering report

**Ain Shams University · MCT464 · Team 10**

Mohamed Fayez Mohamed, 22P0078 · Instructor: Dr. Diaa Emad

[Submission PDF](Progress_3_Report.pdf) · [Editable Word report](Progress_3_Report.docx) · [Read the report on GitHub](REPORT.md)

## Executive summary

The first DDPG agent learned nearby reaching with the custom Franka arm. The official Stage 1 run used **12,414 transitions** in 1,683 episodes. It achieved 97.27% training success and 99% success over the last 100 episodes. The operator stopped the run early. The frozen policy reached the same fixed target ten times in two steps, each time with 0.048828 m final error.

The original Stage 2 obstacle run completed **60,000 transitions**. Its reported final rolling reward was −36.3253 and Episode Q0 was 119.6282. A saved resume record adds 10,105 official transitions to this lineage. Five independent 5,000-transition diagnostics each recorded **zero successes**. Reinitializing the critic reduced the deterministic Q0 error. Doubling the joint increment shortened an offline route from 114 to 58 steps, but yielded 100% final policy saturation. A separate collision witness showed that clear endpoints can enclose a colliding midpoint. Stages 3 and 4 remain planned.

## Evidence and contents

The report has 30 A4 pages, 22 numbered figures and 16 numbered tables. The [evidence manifest](evidence_manifest.csv) indexes source records, stored outputs, numerical claims and provenance. An identifier such as E06 in the report refers to all manifest entries beginning with E06.

- [Saved Stage 1 output](evidence/stage1.txt), [actual Stage 1 learning curve](figures/09-stage1.png) and [official Stage 2 continuation record](evidence/stage2-resume.txt).
- [Saved 0.02 rad output](evidence/action-increment.txt), [transcribed local observations](evidence/local-results.md), [recovery comparison](tables/recovery.csv), [reward fixtures](tables/reward.csv) and [uniform random trajectories](tables/random.csv).
- [All figures](figures/), [source tables](tables/), [archived extracts](evidence/) and [merge ledger for PRs #8–#19](evidence/merged-prs.csv).
- [Implementation snapshot](https://github.com/mohamedfayez-3e3/franka_robot_rl/tree/7c2af8d04a79b07275f28d743875a56a6f38fa8b).

The Cloud checkout lacked the Windows results/progress3/ddpg directory, original official Stage 2 learning curve, checkpoint MAT files, complete original assignment brief and separately named Progress 1 and first_step notebooks. The report uses the project author’s supplied local results where preserved GitHub evidence was unavailable. It does not infer an episode series from aggregates.

## Generate the report

Use a full Git checkout with the historical Live Scripts, Python 3.10+, Pandoc, LibreOffice Writer and Liberation Sans/Serif. Run these commands from the repository root. They read Git objects and local CSVs and write only report artifacts.

```sh
python -m pip install python-docx matplotlib numpy lxml pymupdf pillow
python submission/progress3/scripts/extract_evidence.py
python submission/progress3/scripts/make_figures.py
python submission/progress3/scripts/build_report.py
python submission/progress3/scripts/verify_report.py
```

On Windows, make Pandoc and the LibreOffice program directory containing soffice available on PATH. In the full checkout, the scripts extract the stored matlab/output.xml and embedded image bytes without launching MATLAB. The editable document contains native tables, text and mathematical equations. The builder converts that same DOCX to PDF. The PNG figures retain their source resolution. The Markdown page lists refer to this exact PDF layout; recheck them after changing text, fonts or page size.

## Outstanding requirements

Complete the interrupted gradient and OU exploration audit, verify matched RNG and fingerprints, validate intermediate targets and intermediate collision checks, and demonstrate Stage 2 learning before advancing the curriculum. Recover Stage 2 episode evidence, complete Stages 3–4, compare TD3, conduct ten independent tuning cases, and reserve final evaluation until policy selection is frozen. Confirm the working configuration and compliance assessment against the full official brief.
