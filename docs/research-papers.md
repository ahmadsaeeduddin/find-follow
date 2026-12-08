# Research Papers

A reading list for TraceID, ordered by when each paper becomes useful. **Read a paper when you hit the problem it solves.** It sticks far better than reading ahead.

Each paper links to the experiment it supports in the [journal](journal.md). After reading, fill in the notes block at the bottom so the paper's ideas become decisions in this project.

**Status:** ⬜ To read · 📖 Reading · ✅ Read · ⭐ Read and applied in an experiment

---

## How to read a paper

Use the three-pass method from S. Keshav, *How to Read a Paper*, ACM SIGCOMM CCR, 2007.

1. **Pass 1 (10 min):** title, abstract, introduction, section headings, figures, conclusion. Decide whether it is relevant.
2. **Pass 2 (1 hour):** read fully but skip proofs. Understand every figure and the main results table. Note what you did not understand.
3. **Pass 3 (only for core papers):** re-derive the method in your own words, or re-implement the key part. Stars (★) below mark papers worth this pass.

For each paper, answer the guiding questions in your notes before moving on.

---

## 1. Short-term tracking (experiments E001, E002)

| Status | Paper | Why it matters here |
|---|---|---|
| ⬜ | ★ Bewley, Ge, Ott, Ramos, Upcroft. **Simple Online and Realtime Tracking (SORT).** ICIP 2016. [arXiv:1602.00763](https://arxiv.org/abs/1602.00763) | The baseline you will re-implement: Kalman filter + IoU + Hungarian. |
| ⬜ | Welch, Bishop. **An Introduction to the Kalman Filter.** UNC Chapel Hill, TR 95-041. | Background for SORT's motion model. Read sections 1–2. |
| ⬜ | Kuhn. **The Hungarian Method for the Assignment Problem.** Naval Research Logistics Quarterly, 1955. | Background for the assignment step used in both tracking and stitching. Knowing what it optimises is enough; skip the proofs. |
| ⬜ | Wojke, Bewley, Paulus. **Simple Online and Realtime Tracking with a Deep Association Metric (DeepSORT).** ICIP 2017. [arXiv:1703.07402](https://arxiv.org/abs/1703.07402) | First addition of ReID appearance to SORT. The matching cascade is worth understanding. |
| ⬜ | ★ Zhang et al. **ByteTrack: Multi-Object Tracking by Associating Every Detection Box.** ECCV 2022. [arXiv:2110.06864](https://arxiv.org/abs/2110.06864) | The default tracker. Key idea: a second matching pass for low-score boxes. |
| ⬜ | Cao et al. **Observation-Centric SORT: Rethinking SORT for Robust Multi-Object Tracking (OC-SORT).** CVPR 2023. [arXiv:2203.14360](https://arxiv.org/abs/2203.14360) | Why Kalman filters drift during occlusion and how to fix it. Directly relevant to losing people behind objects. |
| ⬜ | Aharon, Orfaig, Bobrovsky. **BoT-SORT: Robust Associations Multi-Pedestrian Tracking.** arXiv 2022. [arXiv:2206.14651](https://arxiv.org/abs/2206.14651) | Camera-motion compensation and fusing IoU with ReID. The alternative tracker in the config. |

**Guiding questions**
- Why does SORT swap identities when two people cross? What exactly goes wrong in the cost matrix?
- What does ByteTrack recover that SORT throws away, and what new errors could that introduce?
- In my videos, does the camera move? If so, what does that do to the Kalman prediction?

---

## 2. Appearance re-identification (experiment E003)

| Status | Paper | Why it matters here |
|---|---|---|
| ⬜ | Zheng et al. **Scalable Person Re-identification: A Benchmark (Market-1501).** ICCV 2015. | The benchmark and the mAP / Rank-1 metrics. |
| ⬜ | ★ Ye et al. **Deep Learning for Person Re-identification: A Survey and Outlook.** TPAMI 2021. [arXiv:2001.04193](https://arxiv.org/abs/2001.04193) | The map of the whole field. Read the closed-world sections first. |
| ⬜ | Hermans, Beyer, Leibe. **In Defense of the Triplet Loss for Person Re-Identification.** arXiv 2017. [arXiv:1703.07737](https://arxiv.org/abs/1703.07737) | How metric-learning embeddings are trained, and why hard mining matters. |
| ⬜ | ★ Luo, Gu, Liao, Lai, Jiang. **Bag of Tricks and a Strong Baseline for Deep Person Re-identification.** CVPR Workshops 2019. [arXiv:1903.07071](https://arxiv.org/abs/1903.07071) | The practical tricks (BNNeck, label smoothing, warm-up) and their measured effect. A model for how to write ablations. |
| ⬜ | ★ Zhou, Yang, Cavallaro, Xiang. **Omni-Scale Feature Learning for Person Re-Identification (OSNet).** ICCV 2019. [arXiv:1905.00953](https://arxiv.org/abs/1905.00953) | The default ReID model. Why multi-scale features help. |
| ⬜ | He et al. **TransReID: Transformer-based Object Re-Identification.** ICCV 2021. [arXiv:2102.04378](https://arxiv.org/abs/2102.04378) | The transformer alternative in the ablation plan. |
| ⬜ | Zhong, Zheng, Cao, Li. **Re-ranking Person Re-identification with k-reciprocal Encoding.** CVPR 2017. [arXiv:1701.08398](https://arxiv.org/abs/1701.08398) | Improving matches using neighbours of neighbours. Possibly useful for stitching. |
| ⬜ | He et al. **FastReID: A Pytorch Toolbox for General Instance Re-identification.** arXiv 2020. [arXiv:2006.02631](https://arxiv.org/abs/2006.02631) | Engineering reference if you train or fine-tune ReID models. |

**Guiding questions**
- Market-1501 crops are tidy and well centred. How do my crops differ, and what does that do to embedding distances (domain shift)?
- Why L2-normalise embeddings and use cosine distance?
- What makes a crop "good" for ReID? Does my crop-quality score measure that?

---

## 3. Long-term tracklet association (experiments E004 onward, the core contribution)

| Status | Paper | Why it matters here |
|---|---|---|
| ⬜ | ★ Huang, Wu, Nevatia. **Robust Object Tracking by Hierarchical Association of Detection Responses.** ECCV 2008. | The classic tracklet-stitching paper: short reliable tracklets, then association in rounds. Closest in spirit to TraceID. |
| ⬜ | Zhang, Li, Nevatia. **Global Data Association for Multi-Object Tracking Using Network Flows.** CVPR 2008. | Tracking as min-cost flow. Background for the open "Hungarian vs. min-cost flow" question. |
| ⬜ | ★ Du et al. **StrongSORT: Make DeepSORT Great Again.** IEEE TMM 2023. [arXiv:2202.13514](https://arxiv.org/abs/2202.13514) | AFLink (links tracklets without appearance) and GSI (fills gaps by interpolation). Very close to stage 4. |
| ⬜ | Wang et al. **Exploit the Connectivity: Multi-Object Tracking with TrackletNet.** ACM MM 2019. [arXiv:1811.07258](https://arxiv.org/abs/1811.07258) | Learned tracklet-to-tracklet similarity, then clustering. Relevant to "learned stitching weights". |
| ⬜ | Maggiolino et al. **Deep OC-SORT: Multi-Pedestrian Tracking by Adaptive Re-Identification.** ICIP 2023. [arXiv:2302.11813](https://arxiv.org/abs/2302.11813) | How much to trust appearance depending on detection quality. |
| ⬜ | Wagstaff, Cardie, Rogers, Schroedl. **Constrained K-means Clustering with Background Knowledge.** ICML 2001. | Origin of must-link / cannot-link constraints, used by the agglomerative solver and corrections. |

**Guiding questions**
- What does each paper assume about gap length? Do any handle gaps of minutes rather than seconds?
- Which errors can stitching never fix? (Hint: swaps inside a tracklet.)
- How does each method decide *not* to link? What plays the role of my `link_threshold`?

---

## 4. Evaluation and datasets (all experiments)

| Status | Paper | Why it matters here |
|---|---|---|
| ⬜ | Bernardin, Stiefelhagen. **Evaluating Multiple Object Tracking Performance: The CLEAR MOT Metrics.** EURASIP JIVP 2008. | MOTA and ID switches. Know why MOTA is dominated by detection errors. |
| ⬜ | ★ Ristani, Solera, Zou, Cucchiara, Tomasi. **Performance Measures and a Data Set for Multi-Target, Multi-Camera Tracking.** ECCV Workshops 2016. [arXiv:1609.01775](https://arxiv.org/abs/1609.01775) | Defines IDF1, the most relevant metric for this project. Work through an example by hand. |
| ⬜ | ★ Luiten et al. **HOTA: A Higher Order Metric for Evaluating Multi-Object Tracking.** IJCV 2021. [arXiv:2009.07736](https://arxiv.org/abs/2009.07736) | Splits detection from association. Section on metric flaws is especially useful. |
| ⬜ | Milan, Leal-Taixé, Reid, Roth, Schindler. **MOT16: A Benchmark for Multi-Object Tracking.** arXiv 2016. [arXiv:1603.00831](https://arxiv.org/abs/1603.00831) | The MOT benchmark format used for annotations. |
| ⬜ | Sun et al. **DanceTrack: Multi-Object Tracking in Uniform Appearance and Diverse Motion.** CVPR 2022. [arXiv:2111.14690](https://arxiv.org/abs/2111.14690) | Why appearance fails when everyone looks alike. A stress test for ReID. |
| ⬜ | Guo, Pleiss, Sun, Weinberger. **On Calibration of Modern Neural Networks.** ICML 2017. [arXiv:1706.04599](https://arxiv.org/abs/1706.04599) | For the open question of making identity confidence mean what it says. Reliability diagrams, temperature scaling. |

**Guiding questions**
- Build a small example where MOTA is high but IDF1 is low. What does that tell you about what each metric rewards?
- Which metric best captures "lost the target and never got them back"?

---

## 5. Later: detection, queries, activity

Only once the core works.

| Status | Paper | Used for |
|---|---|---|
| ⬜ | Redmon, Divvala, Girshick, Farhadi. **You Only Look Once: Unified, Real-Time Object Detection.** CVPR 2016. [arXiv:1506.02640](https://arxiv.org/abs/1506.02640) | Detector background |
| ⬜ | Zhao et al. **DETRs Beat YOLOs on Real-time Object Detection (RT-DETR).** CVPR 2024. [arXiv:2304.08069](https://arxiv.org/abs/2304.08069) | Alternative detector |
| ⬜ | Radford et al. **Learning Transferable Visual Models From Natural Language Supervision (CLIP).** ICML 2021. [arXiv:2103.00020](https://arxiv.org/abs/2103.00020) | Text queries |
| ⬜ | Li et al. **Person Search with Natural Language Description.** CVPR 2017. [arXiv:1702.05729](https://arxiv.org/abs/1702.05729) | Text-to-person matching (CUHK-PEDES) |
| ⬜ | Feichtenhofer, Fan, Malik, He. **SlowFast Networks for Video Recognition.** ICCV 2019. [arXiv:1812.03982](https://arxiv.org/abs/1812.03982) | Activity recognition |
| ⬜ | Gu et al. **AVA: A Video Dataset of Spatio-temporally Localized Atomic Visual Actions.** CVPR 2018. [arXiv:1705.08421](https://arxiv.org/abs/1705.08421) | Person-level action labels |
| ⬜ | Tong, Song, Wang, Wang. **VideoMAE: Masked Autoencoders are Data-Efficient Learners for Self-Supervised Video Pre-Training.** NeurIPS 2022. [arXiv:2203.12602](https://arxiv.org/abs/2203.12602) | Activity recognition |
| ⬜ | Ravi et al. **SAM 2: Segment Anything in Images and Videos.** arXiv 2024. [arXiv:2408.00714](https://arxiv.org/abs/2408.00714) | Stretch goal: segmentation |

---

## Paper notes

Copy this block for each paper you finish reading.

```markdown
### Short title (Authors, Year)

**Status:** ✅ · **Read on:** YYYY-MM-DD · **Passes:** 1 / 2 / 3

**Problem it solves:** one sentence.
**Key idea:** two or three sentences, in my own words.
**What surprised me:**
**What I did not understand:**
**Answers to the guiding questions:**
**Relevance to TraceID:** which stage, which config option, which experiment.
**Action:** what I will try because of this paper (link to journal entry).
```
