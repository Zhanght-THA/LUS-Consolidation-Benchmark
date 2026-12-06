# Supplementary material

1. [Training configurations for all 36 models](Model_Configuration.csv)
2. [Lesion detection, average precision and FROC sensitivity](R1_lesion_metrics.csv)

The lesion results extend Appendix B to three strict mask IoU thresholds (IoU > 0.20, > 0.30 and > 0.50). Each row represents one model, test track and threshold. The 512 × 512 track contains 1,539 full images with 1,642 reference lesions. The 224 × 224 track contains 3,557 patches with 3,650 reference lesions. The tracks use separate patient partitions.

TP, FP and FN are pooled lesion counts. Precision, recall and F1 are calculated from those counts. AP summarizes the ranked precision–recall curve. The four FROC columns report the maximum lesion sensitivity attainable at or below 0.25, 0.5, 1 and 2 false positives per test input. Sensitivity can repeat across budgets once all available candidates have been included. All performance measures are percentages. The final column identifies the source of the scores used to rank candidates.
