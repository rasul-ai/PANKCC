"""Build PANKCC_data_report.docx (needs python-docx, pandas; run after 01, 06, make_report_figs, 08)."""
import re, subprocess, sys, tempfile
from pathlib import Path
import pandas as pd
from docx import Document
from docx.enum.text import WD_TAB_ALIGNMENT, WD_TAB_LEADER
from docx.oxml import OxmlElement as OE
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor
H = Path(__file__).resolve().parent; O = H / "out"; W = 16.6
c = pd.read_csv(O / "cases.csv", dtype={"case": str}); d = pd.read_csv(O / "deep.csv", dtype={"case": str}); assert (c.case == d.case).all()

def build(pages):
    D = Document(); s = D.sections[0]; s.page_width, s.page_height = Cm(21), Cm(29.7); s.left_margin = s.right_margin = Cm(2.2); s.top_margin = s.bottom_margin = Cm(2)
    for n, sz, b, a in (("Normal", 10.5, 0, 6), ("Title", 22, 0, 4), ("Heading 1", 16, 16, 6), ("Heading 2", 12.5, 10, 4), ("Caption", 9.5, 3, 10), ("List Bullet", 10.5, 0, 3), ("List Number", 10.5, 0, 3)):
        t = D.styles[n]; t.font.name = "Arial"; t.font.size = Pt(sz); t.paragraph_format.space_before = Pt(b); t.paragraph_format.space_after = Pt(a)
        f = t.element.get_or_add_rPr().get_or_add_rFonts(); [f.attrib.pop(qn("w:" + k), None) for k in ("asciiTheme", "hAnsiTheme", "eastAsiaTheme", "cstheme")]
        t.font.color.rgb = RGBColor(0x1F, 0x3A, 0x5F) if n[:2] in ("Ti", "He") else RGBColor(0x55, 0x55, 0x55) if n == "Caption" else RGBColor(0, 0, 0)
    D.styles["Caption"].font.bold = False; heads = []
    def fld(p, code, text=None):
        for k in ("begin", None, "separate"):
            r = p.add_run(); e = OE("w:fldChar") if k else OE("w:instrText")
            if k: e.set(qn("w:fldCharType"), k)
            else: e.text = code; e.set(qn("xml:space"), "preserve")
            r._r.append(e)
        if text is not None: p.add_run(text); end(p)
    def end(p): e = OE("w:fldChar"); e.set(qn("w:fldCharType"), "end"); p.add_run()._r.append(e)
    def rich(p, t):
        for i, x in enumerate(t.split("**")): p.add_run(x).bold = True if i % 2 else None
        return p
    def h(t, l=1): D.add_heading(t, l); heads.append((l, t))
    para = lambda t: rich(D.add_paragraph(), t)
    bul = lambda *x: [rich(D.add_paragraph(style="List Bullet"), t) for t in x]
    num = lambda *x: [rich(D.add_paragraph(style="List Number"), t) for t in x]
    nf = [0]; nt = [0]
    def fig(f, cap, alt, w=W):
        nf[0] += 1; p = D.add_paragraph(); p.paragraph_format.keep_with_next = True; p.paragraph_format.space_after = Pt(0); p.add_run().add_picture(str(O / f), width=Cm(w))._inline.docPr.set("descr", alt); D.add_paragraph(f"Figure {nf[0]}. {cap}", style="Caption")
    def table(rows, widths, cap=None, size=10, keep=True):
        if cap: nt[0] += 1; D.add_paragraph(f"Table {nt[0]}. {cap}", style="Caption").paragraph_format.keep_with_next = True; D.paragraphs[-1].paragraph_format.space_after = Pt(3)
        t = D.add_table(len(rows), len(widths), style="Table Grid"); t.autofit = False
        for j, w in enumerate(widths): t.columns[j].width = Cm(w)
        for i, (r, tr) in enumerate(zip(rows, t.rows)):
            pr = tr._tr.get_or_add_trPr(); pr.append(OE("w:cantSplit"))
            if i == 0: pr.append(OE("w:tblHeader"))
            for j, (v, x) in enumerate(zip(r, tr.cells)):
                x.width = Cm(widths[j]); p = x.paragraphs[0]; f = p.paragraph_format; f.space_after = f.space_before = Pt(2 if size > 9 else .5); f.keep_with_next = keep and i < len(rows) - 1
                rich(p, str(v)); [setattr(q.font, "size", Pt(size)) for q in p.runs]
                if i == 0:
                    for q in p.runs: q.bold = True
                    e = OE("w:shd"); [e.set(qn("w:" + k), u) for k, u in (("val", "clear"), ("color", "auto"), ("fill", "DCE6F2"))]; x._tc.get_or_add_tcPr().append(e)
        D.add_paragraph().paragraph_format.space_after = Pt(2)
    fp = s.footer.paragraphs[0]; fp.add_run("PANKCC dataset report. Contains patient images: do not share outside the team.   Page "); fld(fp, "PAGE", "1"); [setattr(r.font, "size", Pt(8.5)) for r in fp.runs]

    D.add_paragraph("PANKCC training dataset: full documentation and analysis", style="Title")
    D.add_paragraph("26 December 2026. Based on the challenge pages (last updated 25 December 2026), the starter kit and measurements on all 486 training exams.", style="Caption")
    toc_at = D.add_paragraph()

    h("1. Summary")
    bul("**The data is technically clean.** All 486 exams (211 with cancer, 275 without) share one grid, one orientation and one set of header values. Every positive exam has a matching, non-empty label.",
        "**Tumours are small and hard to see.** The median is 7.5 mL and 8 slices. In 113 of 211 exams, tumour voxels are barely distinguishable from the surrounding tissue by brightness.",
        "**The two classes differ outside the tumour.** The amount of below-zero voxels alone predicts cancer with an AUROC of 0.94. With brightness equalized and the tumour area blanked out, a tiny thumbnail still reaches 0.85. Validation scores can therefore look good for the wrong reason.",
        "**The test set comes from one hospital only (ICM),** while 187 of the 486 training exams come from two others. Exams are not marked by source.",
        "**The starter kit rejects a correct final submission.** It expects 150 exams; the rules require 160. This should be raised with the organizers.")

    h("2. The challenge")
    para("PANKCC is an official IEEE ISBI 2027 challenge (Lausanne, 25–28 May 2027), organized by the PINKCC Lab with EPFL. Its goal is to detect and outline pancreatic ductal adenocarcinoma (PDAC) on arterial-phase contrast-enhanced T1-weighted MRI.")
    h("2.1 Tasks and metrics", 2)
    table([("", "Task 1: detection", "Task 2: segmentation"), ("Output", "One cancer probability per exam, 0 to 1", "One 3D binary mask per exam, same shape as the image"), ("Ranked metric", "Localization-aware AUROC", "Mean Dice"), ("Exams used", "All", "Positive exams only"), ("Also reported", "Standard AUROC, sensitivity at 90% specificity, localization rate", "HD95, surface Dice at 2 mm, Dice by tumour size, number of negative exams with a mask")], (3, 6.8, 6.8), "The two tasks")
    bul("**Localization rule:** a positive exam’s probability is replaced by 0 if its mask has a Dice below 0.1 with the true tumour.",
        "**Final rank:** the mean of the two ranks on all 160 test exams. Ties go to the higher localization-aware AUROC.",
        "**Live leaderboard:** sorted by the mean of the two metric values on the 50 public exams. It is indicative only.")
    h("2.2 Dates", 2)
    table([("Date", "Event"), ("18 December 2026", "Training data released (486 exams)"), ("8 January 2027", "Public test set (50 exams) released; submissions open"), ("From 11 January", "Leaderboard updated every Monday and Thursday, using each team’s latest submission"), ("9 February 2027", "Private test set (110 exams) released; submissions must cover all 160"), ("22 February 2027", "Submissions close"), ("23 February 2027", "Final results sent to teams"), ("26 February 2027", "Method description due; ISBI method paper deadline")], (4.2, 12.4), "Timeline")
    h("2.3 Rules that affect the work", 2)
    bul("**Test images are for inference only.** No training, self-supervised learning, pseudo-labelling or fine-tuning on them, and no manual editing of predictions.",
        "**Metadata and geometry must not be used as predictive features.** This covers size, spacing, orientation, field of view and acquisition characteristics, alone or combined with image content. Reading headers for preprocessing is allowed.",
        "**The submitted mask must be the one used to localize the tumour for detection.**",
        "**External data and pretrained models** must be public, accessible to all participants and disclosed.",
        "**No redistribution** outside the team, and no attempt to re-identify patients.",
        "**For the final ranking,** a method description of at least 2 pages is required. The top 3 teams must also share code or a Docker container.")

    h("3. Where the data comes from")
    table([("Set", "ICM", "PANTHER", "Duke", "Total"), ("Training, positive", "119", "92", "0", "211"), ("Training, negative", "180", "0", "95", "275"), ("Public test", "25 positive / 25 negative", "0", "0", "50"), ("Private test", "60 positive / 50 negative", "0", "0", "110"), ("Total", "459", "92", "95", "646")], (4, 5.4, 2.5, 2.2, 2.5), "Exams by source and set, from the challenge Data page (one exam per patient)")
    table([("Source", "Patients", "Label", "Licence"), ("ICM Montpellier, France", "Adults with pancreatic MRI in routine care, January 2015 to December 2026. Several 1.5 T and 3 T scanners; protocols varied. Positives: PDAC confirmed by a tumour board. Negatives: followed for another condition, no pancreatic lesion on MRI.", "Primary tumour drawn by one radiologist, reviewed by a second", "Data use agreement: challenge and non-commercial research, no redistribution"), ("PANTHER, Radboudumc, Netherlands", "92 patients with pathologically confirmed PDAC (Task 1 of the PANTHER challenge).", "Original PANTHER labels, made with a different protocol from ICM", "CC BY-NC 4.0"), ("Duke Liver Dataset, USA", "95 cancer-negative patients, most with signs of liver cirrhosis.", "None", "CC BY-NC-ND 4.0")], (3, 6.6, 3.6, 3.4), "The three sources", 9.5)
    bul("**ICM exclusions:** unenhanced exams, severe artifacts or poor quality, and patients who objected to research use.",
        "**What is labelled:** only the primary tumour. Metastases and other lesions are not labelled, so a positive exam can contain visible disease outside the mask.",
        "**What this implies:** 38% of the training exams (187 of 486) come from hospitals that do not appear in the test set, and each of those hospitals has only one class.")

    h("4. Files and format")
    table([("Item", "Value"), ("Images", "dataset/training_ds/imagesTr/, 486 files named <6 digits>_MRI.nii.gz"), ("Labels", "dataset/training_ds/labelsTr/, 211 files with the same names, positive exams only"), ("Index", "dataset.json: a list “samples” with id, image path, optional label path, dtype, shape and class (0 or 1)"), ("Array size", "256 × 208 × 72 voxels"), ("Voxel size", "1.25 × 1.25 × 3.0 mm (field of view 320 × 260 × 216 mm)"), ("Orientation", "RAS: x increases towards the patient’s right, y towards the front, z towards the head"), ("Data type", "Images int16; labels uint8 with values 0 and 1"), ("Size on disk", "About 2.4 GB of images; median 5.2 MB per exam")], (3.4, 13.2), "File format")
    h("4.1 Preprocessing already done by the organizers (release v2)", 2)
    bul("Resampled to the common grid with Gaussian anti-aliasing and B-spline interpolation. Masks used linear interpolation with a 0.5 threshold.",
        "Cropped or zero-padded to one box centred on the body. The box does not depend on the label.",
        "Background set to 0. Each exam is multiplied by one factor so that the median body intensity is 1000, with slight dithering added.")
    para("The through-plane voxel is 2.4 times larger than the in-plane voxel, so the original slice thickness and in-plane detail cannot be recovered from these files.")
    h("4.2 Using the files with nnU-Net", 2)
    para("The supplied dataset.json is not in nnU-Net format. nnU-Net needs its own dataset.json (channel_names, labels, numTraining, file_ending), image names ending in _0000.nii.gz, and a label file for every exam. An all-zero label must therefore be created for each of the 275 negatives.")

    h("5. Integrity checks")
    table([("Check", "Result"), ("Files listed in dataset.json exist, and no extra files", "Pass: 486 images, 211 labels"), ("Class agrees with label presence", "Pass"), ("Extracted folder matches training_ds.tar", "Pass: contents identical"), ("Same shape, spacing, orientation and affine", "Pass: one value across all 486"), ("Header codes, units and description", "Identical in both classes; description empty"), ("Label geometry equals image geometry", "Pass: 211 of 211"), ("Label values are 0 and 1, never empty", "Pass"), ("Exact duplicate images", "None"), ("Near-duplicates (thumbnail correlation)", "None evident: highest pair 0.78"), ("Tumour voxels lying on background", "Negligible: at most 0.4% of a tumour"), ("Labels in more than one piece", "6 exams, listed in section 7.3"), ("Labels touching the volume edge", "1 exam: 369878_MRI")], (9, 7.6), "Checks on the training set")
    para("The near-duplicate check compares coarse thumbnails. It would catch a repeated scan, but it cannot prove that two different scans are not from the same patient. The documentation states one exam per patient.")

    h("6. Image content")
    fig("fig_planes.png", "One positive exam in three planes (598786_MRI). The orange line is the label. In axial and coronal views the patient’s right is on the left; in the sagittal view the front of the body is on the left.", "Axial, coronal and sagittal MRI views with tumour outline")
    h("6.1 Body coverage", 2)
    q = d.zero_pct
    bul(f"**Background:** a median of {q.median():.0f}% of voxels are exactly zero, ranging from {q.min():.2f}% to {q.max():.0f}%.",
        "**Sides cut off:** tissue reaches the left or right border in 456 of 486 exams, and the front or back border in 252. Arms and skin are often cropped; this is normal for the common box.",
        "**Empty slices:** 12 exams have 1 to 4 zero-padded slices at both the top and the bottom (9 positive, 3 negative).")
    fig("fig_coverage.png", "Variation in coverage: axial view (top) and coronal view (bottom).", "Four exams with different body coverage")
    fig("report_negatives.png", "Eight random negative exams at the same slice position (z = 30). The same slice number shows different anatomy in different patients.", "Eight axial slices from negative exams")
    h("6.2 Brightness", 2)
    med = lambda k: [f"{c[k][c.cls == v].median():,.0f}" for v in (0, 1)]
    table([("Brightness of voxels above zero", "Negative (median exam)", "Positive (median exam)"), *[(n, *med(k)) for n, k in (("1st percentile", "p1"), ("5th percentile", "p5"), ("25th percentile", "p25"), ("Median", "p50"), ("75th percentile", "p75"), ("95th percentile", "p95"), ("99th percentile", "p99"), ("Maximum", "imax"), ("Minimum (all voxels)", "imin"))]], (6.6, 5, 5), "Brightness by class, in stored units")
    para("The bright end varies strongly between exams: the 99th percentile runs from 2,404 to 8,746. MRI brightness has no fixed physical unit, so each exam needs its own normalization.")
    fig("fig_intensity.png", "Left: brightness distribution by class. Right: share of voxels below zero in each exam. The distributions look similar on the left but separate clearly on the right.", "Brightness histogram and below-zero voxel share by class")
    h("6.3 Noise and sharpness", 2)
    para("Positive exams show slightly stronger fine detail or noise in the tissue outside the tumour area (median relative noise 0.061, against 0.056 in negatives). These are simple image measures, not calibrated signal-to-noise values.")

    P = d[d.cls == 1]; CP = c[c.cls == 1]
    h("7. The tumours")
    h("7.1 Size and shape", 2)
    qs = (0, .05, .25, .5, .75, .95, 1); row = lambda n, v, f: (n, *[format(v.quantile(k), f) for k in qs])
    table([("Measure", "Min", "5%", "25%", "Median", "75%", "95%", "Max"), row("Volume (mL)", P.ml, ".1f"), row("Longest axial diameter (mm)", P.axial_diam, ".0f"), row("Equivalent sphere diameter (mm)", P.eq_diam, ".0f"), row("Slices spanned", CP.nslices, ".0f"), row("Largest axial area (cm²)", P.max_area_cm2, ".1f"), row("Elongation (longest / shortest axis)", P.elong, ".1f")], (4.7, *[1.7] * 7), "Tumour size and shape, 211 exams")
    fig("report_positives.png", "Six positive exams from small to large tumours. Each pair shows the full slice and a zoom.", "Six positive exams with tumour outlines")
    fig("fig_tumour.png", "Distribution of tumour size and shape.", "Four histograms of tumour size and shape", 15.6)
    b = pd.cut(P.ml, [0, 4.2, 33.5, 1e9]); g = P.groupby(b, observed=True); n = b.value_counts(sort=False).tolist(); ax = g.axial_diam.median().tolist(); sl = CP.nslices.groupby(b, observed=True).median().tolist()
    table([("Volume group", "Exams", "Share", "Median axial diameter", "Median slices"), *[(k, n[i], f"{100 * n[i] / 211:.0f}%", f"{ax[i]:.0f} mm", f"{sl[i]:.0f}") for i, k in enumerate(("Under 4.2 mL (about < 2 cm)", "4.2 to 33.5 mL (about 2–4 cm)", "Over 33.5 mL (about > 4 cm)"))]], (5.6, 2, 2, 4, 3), "The official metric’s size groups")
    bul("**Class imbalance:** the median tumour fills 0.04% of its volume. A model trained on random patches would rarely see one, so tumour-centred sampling is needed.",
        "**Measured diameter differs from the group names.** The groups assume a sphere, while real tumours are elongated. By longest axial diameter, 38 tumours are 20 mm or less, 126 are 20 to 40 mm and 47 are larger.")
    fig("fig_slices.png", "A median-sized tumour (932254_MRI, 7.2 mL, 8 slices), slice by slice. The first and last frames are just outside the label.", "Ten consecutive slices through one tumour")
    h("7.2 Visibility", 2)
    para("Each tumour was compared with a ring of surrounding tissue, 2 to 4 voxel steps from its edge.")
    bul("**Average brightness:** 81 tumours are more than 5% darker than the ring, 80 more than 5% brighter, and 50 within 5%. PDAC is expected to look darker than normal pancreas in the arterial phase, but the ring also contains fat, vessels and bowel, so this does not measure tumour against pancreas.",
        "**Voxel by voxel:** the median separability is 0.59, where 0.5 means indistinguishable. It is below 0.6 in 113 exams and above 0.8 in only 13.",
        "**Consequence:** brightness thresholds will not work. A model needs shape, texture and anatomical context.")
    fig("fig_visibility.png", "How much tumours stand out from nearby tissue.", "Two histograms of tumour contrast and separability")
    h("7.3 Unusual labels worth viewing", 2)
    fig("fig_extremes.png", "Extreme cases, each at the slice with the largest tumour area.", "Eight unusual tumours")
    pc = CP[CP.ncomp > 1]
    table([("Exam", "Volume", "Why look"), ("992850_MRI", "0.5 mL", "Smallest tumour, 2 slices"), ("701212_MRI", "268.2 mL", "Largest tumour; the next largest is 848571_MRI (204.3 mL)"), ("369878_MRI", "3.1 mL", "Label touches the edge of the volume; the tumour may be cut off, although the Data page says the box never cuts a tumour"), ("933171_MRI", "4.6 mL", "Most elongated single-piece label"), *[(r.case, f"{r.ml:.1f} mL", f"Label in two pieces; the larger holds {"over 99" if r.largest_frac > .99 else format(100 * r.largest_frac, ".0f")}% of the volume") for r in pc.itertuples()]], (3.2, 2.6, 10.8), "Exams to review")
    para("These are not proven errors. A radiologist should judge them.")
    h("7.4 Location", 2)
    para("Tumour centres cluster to the right of the image midline (130 of 211), consistent with the pancreatic head, with a tail towards the patient’s left. The dataset has no pancreas or head/body/tail labels, so this is inferred from position only.")
    fig("fig_location.png", "Tumour density in three projections. The dashed box contains every labelled tumour voxel; the solid box fully contains 189 of 211 tumours.", "Tumour location heat maps in three planes")
    table([("Box", "x range", "y range", "z range", "Size (voxels)", "Tumours fully inside"), ("Dashed", "29–194", "62–171", "0–55", "166 × 110 × 56", "211 (100%)"), ("Solid", "53–173", "71–157", "7–51", "121 × 87 × 45", "189 (90%)")], (2, 2.4, 2.4, 2.2, 3.6, 4), "Tumour boxes in voxel indices, starting at 0")
    bul("The dashed box is 27% of the volume, so a crop with some margin would save memory and remove irrelevant anatomy. Test tumours could fall outside it, so the crop should be generous.",
        "**Location alone is not enough.** Predicting the same average tumour zone for every exam gives a cross-validated mean Dice of 0.07 and passes the 0.1 localization rule in 30% of positive exams (8% for small tumours).")

    h("8. Main risk: shortcuts between the classes")
    para("Simple classifiers were given information that contains no direct view of the tumour, and tested with 5-fold cross-validation repeated three times. If the classes differed only by the tumour, the results would stay close to 0.5.")
    fig("fig_shortcut.png", "How well non-tumour information predicts the class. “Tumour area” is the dashed box of Figure 10. The first three rows and the body-size row use the whole image.", "Bar chart of AUROC for shortcut features")
    bul("**Below-zero voxels are the strongest cue.** At least 0.02% of voxels are below zero in 147 of 211 positives but only 9 of 275 negatives. They mostly sit beside tissue, which is consistent with interpolation overshoot, so they probably reflect how each source was processed.",
        "**Clipping helps but does not solve it.** Setting negative values to 0 removes that cue. Brightness and texture away from the tumour still give 0.80 to 0.85.",
        "**Body size and coverage are weak cues (0.58),** which suggests release v2 did remove most geometric differences.")
    para("**Likely cause.** PANTHER is entirely positive and Duke entirely negative, so hospital and class are mixed together. Some of the signal may be real biology, such as cirrhosis in the Duke patients or disease outside the pancreas. Without source labels the two cannot be separated, nor can the size of the problem within ICM be measured.")
    para("**Why it matters.** The test set is ICM only. A model relying on source differences would lose that advantage, and its validation score would be too optimistic. Deliberately using acquisition characteristics would also break the rules, so the measurements in this section are for diagnosis only.")

    h("9. What the metrics demand")
    h("9.1 Dice is unforgiving for small tumours", 2)
    para("Each true mask was slightly altered and compared with the original.")
    fig("fig_sensitivity.png", "Median Dice after a small error. “Too big” and “too small” change the outline by one voxel (1.25 mm) in-plane.", "Bar chart of Dice after small mask errors by tumour size")
    para("Being one slice off costs about a third of the score for a small tumour. Slice-direction accuracy therefore deserves attention, and Dice should always be reported by tumour size.")
    h("9.2 How far scores can be trusted", 2)
    table([("True AUROC", "Public test (25 / 25)", "Final test (85 / 75)", "Training, all (211 / 275)", "Training, ICM only (119 / 180)"), ("0.70", "± 0.15", "± 0.08", "± 0.05", "± 0.06"), ("0.80", "± 0.12", "± 0.07", "± 0.04", "± 0.05"), ("0.90", "± 0.09", "± 0.05", "± 0.03", "± 0.04")], (2.6, 3.3, 3.3, 3.6, 3.8), "Approximate 95% uncertainty of a measured AUROC (Hanley–McNeil formula; positives / negatives)")
    para("Two models that differ by 0.05 cannot be told apart on the public leaderboard. Decisions should rest on cross-validation, not on leaderboard position.")
    h("9.3 Empty or non-empty mask", 2)
    para("On a positive exam, an empty mask scores 0 for Dice and sets the detection probability to 0. On a negative exam, a non-empty mask changes neither ranked metric, although it is counted and reported, and the instructions ask for an empty one. When the model is unsure, submitting its best candidate region with a low probability is safer than an empty mask.")

    h("10. Submission format")
    bul("**submission.zip** contains classification.csv and a folder labelsTs/.",
        "**classification.csv** has the columns filename_stem and malignant, with one row per exam (for example A_MRI,0.91).",
        "**labelsTs/<filename_stem>.npz.gz** holds one run-length encoded mask per exam, with keys values (uint8), lengths (uint32) and shape. NIfTI masks are rejected.",
        "**Every exam needs both** a probability and a readable mask of the right shape. Otherwise the whole submission is rejected.")
    para("The format was tested with training labels standing in for predictions:")
    table([("Test", "Result"), ("Convert 160 masks and read them back", "All 160 identical"), ("50 exams, preliminary phase", "Accepted (37 KB)"), ("150 exams, final phase", "Accepted (104 KB)"), ("160 exams, final phase", "**Rejected:** “160 files in labelsTs/, expected 150”")], (8, 8.6), "Submission checks with the starter kit")
    h("10.1 Inconsistencies in the challenge material", 2)
    table([("Topic", "Website", "Starter kit", "Suggested action"), ("Final phase size", "160 exams", "check_submission.py and README say 150", "Ask the organizers. The kit was at its latest online version on 26 December"), ("Detection metric", "Localization-aware AUROC", "README describes plain AUROC; metrics.py is localization-aware", "Follow the website and metrics.py"), ("Mask shape", "Must match the image", "check_submission.py does not compare with the image shape", "Check 256 × 208 × 72 yourself"), ("Folder name", "PANKCC_train", "Supplied folder is training_ds", "None needed")], (3, 3.6, 5, 5), "Differences found", 9.5)

    h("11. Recommended pipeline")
    num("**Look at 30 to 40 exams** of both classes in the local viewer (eda/viewer.py), including those in section 7.3.",
        "**Ask the organizers** for each exam’s source and for a corrected checker.",
        "**Fix five folds** balanced by class and tumour size, and by source if provided. Report ICM-only results separately when possible.",
        "**Preprocess:** clip values below 0, normalize each exam, and crop generously around the tumour zone.",
        "**Augment** brightness, contrast, noise and blur strongly, to weaken source cues.",
        "**Train one 3D segmentation model** (nnU-Net, residual encoder version) on all exams, with empty masks for negatives and tumour-centred sampling.",
        "**Take the exam probability from the predicted tumour region.** Add a second classifier on the cropped region only if exams are ranked poorly.",
        "**Repeat the shortcut test on the model:** blank out the tumour area and check that the probability drops.",
        "**Submit a complete test archive as soon as the public set opens** on 8 January.")
    h("11.1 Open questions", 2)
    bul("Which source does each exam come from?", "Is the final phase 160 exams, and will the checker be updated?", "Is the tumour in 369878_MRI cut off?", "When will the full annotation guidelines be available? The Data page says they will be part of the dataset documentation; they are not in the supplied files.",
        "Where will training run? The current computer has no NVIDIA GPU, and any cloud service must fit the ICM data agreement.")

    h("12. Limits of this analysis")
    bul("No radiologist reviewed the images or labels for this report. Label quality was checked technically, not clinically.",
        "Scanner, field strength, age, sex and tumour stage are not provided, so they could not be analysed.",
        "Results cannot be split by source, because the files do not identify it.",
        "Diameters are measured between voxel centres and may be about one voxel too short.")

    h("Appendix A. All positive exams")
    para("Sorted by exam number. Contrast is the tumour’s mean brightness relative to the surrounding ring. Centre is the voxel index (x, y, z), starting at 0.")
    m = CP.merge(P[["case", "axial_diam", "sep_auc"]], on="case").sort_values("case")
    table([("Exam", "Volume (mL)", "Axial diameter (mm)", "Slices", "Contrast", "Separability", "Centre"), *[(r.case, f"{r.ml:.1f}", f"{r.axial_diam:.0f}", int(r.nslices), f"{round(100 * r.contrast) or 0:+d}%".replace("+0%", "0%").replace("-", "−"), f"{r.sep_auc:.2f}", f"{r.cx:.0f}, {r.cy:.0f}, {r.cz:.0f}") for r in m.itertuples()]], (2.6, 2.1, 2.8, 1.6, 2, 2.7, 2.8), None, 8.5, False)
    h("Appendix B. All negative exams")
    para("275 exams. Every name ends in _MRI.")
    p = D.add_paragraph(", ".join(x[:-4] for x in sorted(c.case[c.cls == 0]))); [setattr(r.font, "size", Pt(9)) for r in p.runs]
    h("Appendix C. Analysis files")
    table([("File in eda/", "Content"), ("viewer.py", "Local three-plane viewer for all exams"), ("out/cases.csv", "One row per exam: class, header values, brightness percentiles, coverage, tumour volume, extent, centre, pieces, contrast"), ("out/deep.csv", "One row per exam: padding, background share, below-zero share, brightness and texture outside the tumour area, diameters, elongation, Dice sensitivity, separability"), ("01_scan.py, 06_deep_scan.py", "Produce the two tables"), ("07_stats.py", "Descriptive statistics, shortcut tests and location baseline"), ("02_figures.py, 08_report_figs.py", "Figures"), ("05_report.py", "Builds this document")], (5.2, 11.4), None)
    h("References")
    for t in ("PANKCC Challenge website: Description, Data, Evaluation, Rules, Resources and Timeline pages, accessed 26 December 2026. pankcc.pinkcc.com", "Betancourt Tarifa AS, et al. PANTHER challenge report. Med Image Anal. 2026;113:104186. doi:10.1016/j.media.2026.104186", "PANTHER Challenge: Public Training Dataset (v1.0). Zenodo; 2025. zenodo.org/records/15192302", "Macdonald JA, et al. Duke Liver Dataset. Radiol Artif Intell. 2023;5(5):e220275. doi:10.1148/ryai.220275"): bul(t)
    para("The three papers and datasets are cited as given on the challenge Data page. Publications must cite the challenge and each source dataset used.")
    # contents list: a real Word TOC field, pre-filled so it reads correctly before it is updated
    ent = [t for l, t in heads if l == 1]; ps = [toc_at.insert_paragraph_before() for _ in ent]; toc_at._p.getparent().remove(toc_at._p)
    for i, (p, t) in enumerate(zip(ps, ent)):
        p.paragraph_format.space_after = Pt(1); p.paragraph_format.tab_stops.add_tab_stop(Cm(W), WD_TAB_ALIGNMENT.RIGHT, WD_TAB_LEADER.DOTS)
        if i == 0: fld(p, ' TOC \\o "1-1" \\h \\z ')
        p.add_run(f"{t}\t{pages.get(t, '')}")
        if i == len(ent) - 1: end(p)
    D.core_properties.title = "PANKCC training dataset: full documentation and analysis"; D.core_properties.author = ""
    return D, ent

def render(path, out): subprocess.run(["soffice", "--headless", "--convert-to", "pdf", "--outdir", out, str(path)], check=True, capture_output=True); return subprocess.run(["pdftotext", "-layout", f"{out}/{path.stem}.pdf", "-"], check=True, capture_output=True, text=True).stdout.split("\f")
if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else tempfile.mkdtemp(); f = H / "PANKCC_data_report.docx"; D, ent = build(type("Z", (dict,), {"get": lambda *_: "0"})()); t = Path(out) / f.name; D.save(t)
    find = lambda tx: {e: next((i + 1 for i, p in enumerate(tx) if re.search(rf"^\s*{re.escape(e)}\s*$", p, re.M)), "?") for e in ent}
    pg = find(render(t, out)); D, _ = build(pg); D.save(f); assert find(render(f, out)) == pg; print(pg)
