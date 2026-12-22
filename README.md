# Brugada Type 1 ECG Pattern Detection

**Deep learning for single-lead ECG morphology classification using PyTorch.**

A research project investigating whether a one-dimensional convolutional neural network (1D CNN) can identify the Brugada type 1 pattern in individual ECG beats. The workflow covers signal quality assessment, preprocessing, patient-independent evaluation, hyperparameter optimization and model interpretability.

## Results at a glance

| Metric | Held-out test set |
| - | -: |
| Average precision (PR-AUC, AP) | **0.819** |
| ROC-AUC | 0.954 |
| Sensitivity (recall) | 91.76% |
| Specificity | 86.54% |
| Precision | 65.68% |
| F1-score | 0.766 |
| Balanced accuracy | 89.15% |

Results are measured at the **signal level** on 1,218 beats from 7 held-out patients, using a decision threshold of 0.40 selected on development data. The positive-class prevalence in the test set is 21.92%.

## Dataset

The dataset contains segmented ECG beats from six precordial leads (V1–V6), stored as individual MATLAB files with associated annotations. Each input represents one beat from one lead, rather than a simultaneous six-lead recording.

| Dataset | Signals | Patients | Positive | Negative |
| - | -: | -: | -: | -: |
| Original | 10,592 | 33 | 2,011 | 8,581 |
| Cleaned | 10,577 | 33 | 2,007 | 8,570 |
| Development | 9,359 | 26 | 1,740 | 7,619 |
| Test | 1,218 | 7 | 267 | 951 |

Original labels are mapped from `1` (type 1 pattern present) and `99` (pattern absent) to binary labels `1` and `0`. A negative signal does not necessarily indicate a patient without Brugada syndrome.

The original ECG data are required to reproduce the experiments. Access and redistribution permissions must be established before sharing clinical data.

## Methodology

```mermaid
flowchart LR
    A[Raw ECG beats] --> B[Quality audit and preprocessing]
    B --> C[Patient-level split]
    C --> D[Development: 5-fold grouped CV]
    C --> E[Held-out test]
    D --> F[Optuna and threshold selection]
    F --> G[Final CNN training]
    G --> H[Test evaluation]
    E --> H
    H --> I[Interpretability]
```

### Signal preprocessing

- Metadata extraction and consistency checks across MATLAB files and annotation records.

- Linear detrending to remove baseline drift.

- Polyphase resampling of 801-sample beats to 252 samples; existing 252-sample beats retain their length.

- Review of extreme signal statistics by patient and lead, followed by exclusion of 15 signals.

- Per-signal z-score normalization, with a non-normalized branch retained for comparison.

### Experimental design

Patients are separated into development and test subsets (seed 43). GroupKFold, StratifiedGroupKFold and patient-level stratification are compared; five StratifiedGroupKFold folds are retained for model development. Class imbalance is addressed using weighted binary cross-entropy, with weights computed from training labels. Optuna is used for hyperparameter search, followed by threshold analysis using out-of-fold predictions and controlled comparisons of kernel size, regularization, patience and learning-rate scheduling.

The normalized configuration is selected for final training on all development signals. The final notebook records no changes to the configuration after test evaluation.

## Model architecture

The selected CNN operates directly on a single-channel, 252-sample waveform.

```text
Input (1 × 252)
  → Conv1D blocks (64 → 32 → 64 → 128 channels)
  → Global average pooling
  → Dropout
  → Linear classifier (1 logit)
  → Sigmoid probability at inference
```

Each convolutional block contains convolution, batch normalization, ReLU and max pooling.

| Hyperparameter | Selected value |
| - | -: |
| Kernel size | 5 |
| Dropout | 0.2125 |
| Optimizer | Adam |
| Learning rate | 0.008679 |
| Batch size | 16 |
| Weight decay | 0 |
| Early-stopping patience (development) | 10 |
| Final training epochs | 4 |
| Decision threshold | 0.40 |

## Evaluation and interpretability

The final confusion matrix is:

| Actual / predicted | Pattern absent | Pattern present |
| - | -: | -: |
| Pattern absent | 823 | 128 |
| Pattern present | 22 | 245 |

The model detects 245 of 267 positive test signals. Its sensitivity is high relative to its precision, with 128 false positives. Performance is also examined by patient and lead rather than relying solely on aggregate metrics.

### Explainable AI

Two complementary post-hoc methods investigate the temporal regions influencing the positive-class prediction:

- **1D Grad-CAM:** gradient-based localization of regions contributing positively to the model output.

- **Occlusion analysis:** measures changes in the positive-class logit when successive waveform windows are masked. Applied to representative examples and all 1,218 test signals.

![Representative Grad-CAM output]\(assets/gradcam_example.png)

![Mean occlusion importance by classification group]\(assets/occlusion_summary.png)

These visualizations describe model behavior; they do not establish clinical validity or causal explanations. An exploratory patient-level aggregation rule is also studied using development out-of-fold predictions, but is not part of the final signal-level classifier.

## Repository guide

| Notebook | Purpose |
| - | - |
| [01 – Dataset exploration](notebooks/01_dataset_exploration.ipynb) | Metadata, class balance and raw ECG visualization |
| [02 – Dataset preparation](notebooks/02_dataset_preparation.ipynb) | File indexing, annotation consistency and signal quality checks |
| [03 – Preprocessing](notebooks/03_dataset_preprocess.ipynb) | Detrending, resampling, outlier review and normalization |
| [04 – Partitioning](notebooks/04_partition_%26_preparation.ipynb) | Patient-independent split and cross-validation strategy |
| [04-2 – Non-normalized partitioning](notebooks/04-2_partition%28no_normalized%29.ipynb) | Alternative preprocessing branch |
| [05 – PyTorch pipeline](notebooks/05_pipeline_pytorch.ipynb) | Optional dataset and DataLoader sanity checks |
| [06 – Experimental configuration](notebooks/06_experimental_configuration.ipynb) | Baseline CNN, Optuna, validation and final configuration selection |
| [06-2 – Non-normalized experiments](notebooks/06-2_experimental_configuration%28no_normalized%29.ipynb) | Comparison without z-score normalization |
| [07 – Final training](notebooks/07_final_training.ipynb) | Final evaluation, error analysis and explainability |

## Reproducing the workflow

The notebooks use Python 3.11, NumPy, pandas, SciPy, Matplotlib, scikit-learn, PyTorch, Optuna and Jupyter. The final experiment was run on CPU.

Create an isolated environment and install the dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install numpy pandas scipy matplotlib scikit-learn torch optuna jupyter
cd notebooks
jupyter notebook
```

Place the authorized source data in `notebooks/data/`, including `all_anotaciones.csv` and the `all_signals/` directory. Run notebooks 01–04, optionally 05, then the experimental notebooks 06 and 06-2, and finally 07. Run the corresponding 04-2 partitioning notebook before 06-2. Ensure the saved split artifacts match the intended data branch before final training. Notebook 06 exports the normalized configuration consumed by notebook 07.

Key generated artifacts include cleaned signal arrays, split indices and metadata, the selected configuration JSON, the final PyTorch state dictionary and evaluation outputs. Exact dependency versions and availability of generated artifacts have not been independently verified.

## Limitations

- Only 33 distinct patients are represented; repeated beats are correlated and do not constitute independent patient observations.

- The test set contains seven patients, limiting conclusions about generalization. No external validation is reported.

- Outlier review was performed before partitioning; a prospective or development-only quality-control protocol would strengthen evaluation independence.

- Sampling frequency is not documented in the supplied dataset; waveform positions are expressed in samples rather than physical time.

- Signal-level pattern detection is not equivalent to patient-level diagnosis of Brugada syndrome.

This project is intended for research and educational purposes, not clinical decision-making.

## References

- Acharya, U. R., Oh, S. L., Hagiwara, Y., Tan, J. H., Adam, M., Gertych, A., & Tan, R. S. (2017). *A deep convolutional neural network model to classify heartbeats*. Computers In Biology And Medicine, 89, 389-396. [https://doi.org/10.1016/j.compbiomed.2017.08.022](https://doi.org/10.1016/j.compbiomed.2017.08.022)

- Altalhan, M., Algarni, A., & Alouane, M. T. (2025). *Imbalanced Data Problem in Machine Learning: A Review*. IEEE Access, 13, 13686-13699. [https://doi.org/10.1109/access.2025.3531662](https://doi.org/10.1109/access.2025.3531662)

- Ansel, J., Yang, E., He, H., Gimelshein, N., Jain, A., Voznesensky, M., Bao, B., Bell, P., Berard, D., Burovski, E., Chauhan, G., Chourdia, A., Constable, W., Desmaison, A., DeVito, Z., Ellison, E., Feng, W., Gong, J., Gschwind, M., . . . Chintala, S. (2024). PyTorch 2: Faster Machine Learning Through Dynamic Python Bytecode Transformation and Graph Compilation. *ACM International Conference On Architectural Support For Programming Languages And Operating Systems (ASPLOS)*, 929-947. [https://doi.org/10.1145/3620665.3640366](https://doi.org/10.1145/3620665.3640366)

- Antzelevitch, C., Brugada, P., Borggrefe, M., Brugada, J., Brugada, R., Corrado, D., Gussak, I., LeMarec, H., Nademanee, K., Riera, A. R. P., Shimizu, W., Schulze-Bahr, E., Tan, H., & Wilde, A. (2005). *Brugada Syndrome: Report of the Second Consensus Conference*. Circulation, 111(5), 659-670. [https://doi.org/10.1161/01.cir.0000152479.54298.51](https://doi.org/10.1161/01.cir.0000152479.54298.51)

- Akiba, T., Sano, S., Yanase, T., Ohta, T., & Koyama, M. (2019). *Optuna: a next-generation hyperparameter optimization framework.&#x20;*&#x50;roceedings of the 25th ACM SIGKDD Inter- national Conference on Knowledge Discovery & Data Mining.

- Bishop, C. M. (2006). *Pattern Recognition and Machine Learning*. Springer. Bizopoulos, P., & Koutsouris, D. (2018). *Deep Learning in Cardiology.&#x20;*&#x49;EEE Reviews In Biomedical Engineering. [https://doi.org/10.1109/rbme.2018.2885714](https://doi.org/10.1109/rbme.2018.2885714)

- Ebrahimi, Z., Loni, M., Daneshtalab, M., & Gharehbaghi, A. (2020). *A review on deep learning methods for ECG arrhythmia classification*. Expert Systems With Applications X, 7, 100033. [https://doi.org/10.1016/j.eswax.2020.100033](https://doi.org/10.1016/j.eswax.2020.100033)

- Goodfellow, Bengio & Courville (2016). *Deep Learning.&#x20;*&#x54;he MIT press. [http://www.deeplearningbook.org](http://www.deeplearningbook.org)

- Gourraud, J., Barc, J., Thollet, A., Marec, H. L., & Probst, V. (2017). *Brugada syndrome: Diagnosis, risk stratification and management.&#x20;*&#x41;rchives Of Cardiovascular Diseases, 110(3), 188-195. [https://doi.org/10.1016/j.acvd.2016.09.009](https://doi.org/10.1016/j.acvd.2016.09.009)

- Hannun, A. Y., Rajpurkar, P., Haghpanahi, M., Tison, G. H., Bourn, C., Turakhia, M. P., & Ng, A. Y. (2018). *Cardiologist-level arrhythmia detection and classification in ambulatory electrocardiograms using a deep neural network*. Nature Medicine, 25(1), 65-69. [https://doi.org/10.1038/s41591-018-0268-3](https://doi.org/10.1038/s41591-018-0268-3)

- Hsieh, C., Li, Y., Hwang, B., & Hsiao, C. (2020). *Detection of Atrial Fibrillation Using 1D Convolutional Neural Network*. Sensors, 20(7), 2136. [https://doi.org/10.3390/s20072136](https://doi.org/10.3390/s20072136)

- Ioffe, S., & Szegedy, C. (2015, 11 febrero). *Batch Normalization: Accelerating Deep Network Training by Reducing Internal Covariate Shift*. [arXiv.org](https://arXiv.org). [https://arxiv.org/abs/1502.03167v3](https://arxiv.org/abs/1502.03167v3)

- Kingma, D. P., & Ba, J. (2014). *Adam: A Method for Stochastic Optimization.&#x20;*&#x61;rXiv (Cornell University). [https://doi.org/10.48550/arxiv.1412.6980](https://doi.org/10.48550/arxiv.1412.6980)

- Liao, S., Bokhari, M., Chakraborty, P., Suszko, A., Jones, G., Spears, D., Gollob, M., Zhang, Z., Wang, B., & Chauhan, V. S. (2022). *Use of Wearable Technology and Deep Learning to Improve the Diagnosis of Brugada Syndrome*. JACC. Clinical Electrophysiology, 8(8), 1010-1020. [https://doi.org/10.1016/j.jacep.2022.05.003](https://doi.org/10.1016/j.jacep.2022.05.003)

- Liu, C., Liu, C., Hu, K., Tseng, V. S., Chang, S., Lin, Y., Lo, L., Chung, F., Chao, T., Tuan, T., Liao, J., Lin, C., Chang, T., Fann, C. S., Higa, S., Yagi, N., Hu, Y., & Chen, S. (2021). *A Deep Learning–Enabled Electrocardiogram Model for the Identification of a Rare Inherited Arrhythmia: Brugada Syndrome*. Canadian Journal Of Cardiology, 38(2), 152-159. [https://doi.org/10.1016/j.cjca.2021.08.014](https://doi.org/10.1016/j.cjca.2021.08.014)

- Masters, D., & Luschi, C. (2018). Revisiting Small Batch Training for Deep Neural Networks. [arXiv.org](https://arXiv.org). [https://arxiv.org/abs/1804.07612](https://arxiv.org/abs/1804.07612)

- Melo, L., Ciconte, G., Christy, A., Vicedomini, G., Anastasia, L., Pappone, C., & Grant, E. (2023). *Deep learning unmasks the ECG signature of Brugada syndrome*. PNAS Nexus, 2(11), pgad327. [https://doi.org/10.1093/pnasnexus/pgad327](https://doi.org/10.1093/pnasnexus/pgad327)

- Micheli, A., Natali, M., Pedrelli, L., Simone, L., Morales, M., Piacenti, M., & Vozzi, F. (2023). *Analysis and Interpretation of ECG Time Series Through Convolutional Neural Networks in Brugada Syndrome Diagnosis. Lecture Notes In Computer Science*, 26-36. [https://doi.org/10.1007/978-3-031-44216-2_3](https://doi.org/10.1007/978-3-031-44216-2_3)

- Nguyen, C. V., & Do, C. D. (2025). *Transfer learning in ECG diagnosis: Is it effective?&#x20;*&#x50;LoS ONE, 20(5), e0316043. [https://doi.org/10.1371/journal.pone.0316043](https://doi.org/10.1371/journal.pone.0316043)

- PyTorch Documentation (2026) — PyTorch 2.14.0 Documentation. [https://docs.pytorch.org/docs/stable/index.html](https://docs.pytorch.org/docs/stable/index.html)

- Regulation (EU) 2016/679 of the European Parliament and of the Council of 27 April 2016 on the Protection of Natural Persons with Regard to the Processing of Personal Data and on the Free Movement of Such Data, and Repealing Directive 95/46/EC (General Data Protection Regulation) (Text with EEA Relevance). 4 de mayo de 2016, [http://data.europa.eu/eli/reg/2016/679/2016-05-04](http://data.europa.eu/eli/reg/2016/679/2016-05-04)

- Regulation (EU) 2017/745 of the European Parliament and of the Council of 5 April 2017 on medical devices, amending Directive 2001/83/EC, Regulation (EC) No 178/2002 and Regulation (EC) No 1223/2009 and repealing Council Directives 90/385/EEC and 93/42/EEC (Text with EEA relevance. )

- Regulation (EU) 2024/1689 of the European Parliament and of the Council of 13 June 2024 Laying down Harmonised Rules on Artificial Intelligence and Amending Regulations (EC) No 300/2008, (EU) No 167/2013, (EU) No 168/2013, (EU) 2018/858, (EU) 2018/1139 and (EU) 2019/2144 and Directives 2014/90/EU, (EU) 2016/797 and (EU) 2020/1828 (Artificial Intelligence Act) (Text with EEA Relevance). 13 de junio de 2024, [http://data.europa.eu/eli/reg/2024/1689/oj](http://data.europa.eu/eli/reg/2024/1689/oj)

- Resta, M., Monreale, A., & Bacciu, D. (2021). *Occlusion-Based Explanations in Deep Recurrent Models for Biomedical Signals*. Entropy, 23(8), 1064. [https://doi.org/10.3390/e23081064](https://doi.org/10.3390/e23081064)

- Romero, J., Li, D. L., Avendano, R., Diaz, J. C., Tung, R., & Di Biase, L. (2019). *Brugada Syndrome: Progress in Genetics, Risk Stratification and Management.&#x20;*&#x41;rrhythmia & Electrophysiology Review, 8(1), 19-27.[https://doi.org/10.15420/aer.2018.66.2](https://doi.org/10.15420/aer.2018.66.2)

- Sahebnasagh, M., & Farjoo, M. H. (2025). *Artificial intelligence for Brugada syndrome diagnosis and gene variants interpretation*. American Journal Of Cardiovascular Disease, 15(1), 1-12. [https://doi.org/10.62347/yqhq1079](https://doi.org/10.62347/yqhq1079)

- Sau, A., Pastika, L., Sieliwonczyk, E., Patlatzoglou, K., Ribeiro, A. H., McGurk, K. A., Zeidaabadi, B., Zhang, H., Macierzanka, K., Mandic, D., Sabino, E., Giatti, L., Barreto, S. M., Camelo, L. D. V., Tzoulaki, I., O’Regan, D. P., Peters, N. S., Ware, J. S., Ribeiro, A. L. P., . . . Ng, F. S. (2024). *Artificial intelligence-enabled electrocardiogram for mortality and cardiovascular risk estimation: a model development and validation study.&#x20;*&#x54;he Lancet Digital Health, 6(11), e791-e802. [https://doi.org/10.1016/s2589-7500(24)00172-9](https://doi.org/10.1016/s2589-7500\(24\)00172-9)

- Saubari, N., Wang, K., Muwardi, R., & Pranolo, A. (2026). *Improving Convolutional Neural Network Performance Using Alpha-Based Adaptive Pooling for Image Classification*. Computers, Materials & Continua/Computers, Materials & Continua (Print), 87(3), 1-10. [https://doi.org/10.32604/cmc.2026.077087](https://doi.org/10.32604/cmc.2026.077087)

- S*cikit-learn: Machine learning in Python&#x20;*- *scikit-learn 1.9.1 documentation (2026)*. [https://scikit-learn.org](https://scikit-learn.org)

- SciPy documentation (2026). *SciPy v1.18.0 Manual.&#x20;*[https://docs.scipy.org/doc/scipy/index.html](https://docs.scipy.org/doc/scipy/index.html)

- Selvaraju, R. R., Cogswell, M., Das, A., Vedantam, R., Parikh, D., & Batra, D. (2019).

- *Grad-CAM: Visual Explanations from Deep Networks via Gradient-Based Localization*. International Journal Of Computer Vision, 128(2), 336-359. [https://doi.org/10.1007/s11263-019-01228-7](https://doi.org/10.1007/s11263-019-01228-7)

- Goldberger, A. L., Goldberger, Z. D., & Shvilkin, A. (2017). *Goldberger’s Clinical Electrocardiography: A Simplified Approach.*

- Storås, A. M., Mæland, S., Isaksen, J. L., Hicks, S. A., Thambawita, V., Graff, C., Hammer, H. L., Halvorsen, P., Riegler, M. A., & Kanters, J. K. (2025). *Evaluating gradient-based explanation methods for neural network ECG analysis using heatmaps*. Journal Of The American Medical Informatics Association, 32(1), 79-88. [https://doi.org/10.1093/jamia/ocae280](https://doi.org/10.1093/jamia/ocae280)

- Torner Pagès, M., Arbelo, E., & Palmieri, F. *Brugada syndrome type I pattern recognition: Use of CNNs for image-based ECG analysis*.

- World Health Organization: WHO. (2025). *Cardiovascular diseases (CVDs)*. [https://www.who.int/news-room/fact-sheets/detail/cardiovascular-diseases-(cvds)](https://www.who.int/news-room/fact-sheets/detail/cardiovascular-diseases-\(cvds\))

## Author

Ainhoa Navarro Sandoval · MSc Biomedical Engineering · BSc Physics
