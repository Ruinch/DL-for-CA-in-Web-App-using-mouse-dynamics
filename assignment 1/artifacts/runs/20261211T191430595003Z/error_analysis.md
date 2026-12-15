# Error analysis

Selected 3 distinct observed error/disagreement cases from seed 42.

### Case 1

MLP missed attack; least-supported available subtype. Source `Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv`, data-row index 18889, original label `DDoS`. MLP score 0.996894 at threshold 0.999905; tree score 0.557547 at threshold 0.692778. Distances to the BENIGN and ATTACK training medians in scaled feature space are 11.189 and 10.784.

The accompanying feature table gives original values, training percentiles and exact contributions to the logistic baseline's logit. Use those observations to discuss overlap between traffic classes and the effect of the selected threshold. Median distances describe geometry; they do not reproduce the MLP or tree decision rule. A feature contribution from the logistic model explains that baseline only.

### Case 2

MLP false alarm; highest finite packet rate among false alarms. Source `Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv`, data-row index 231841, original label `BENIGN`. MLP score 0.999944 at threshold 0.999905; tree score 0.000000 at threshold 0.692778. Distances to the BENIGN and ATTACK training medians in scaled feature space are 13.760 and 14.814.

The accompanying feature table gives original values, training percentiles and exact contributions to the logistic baseline's logit. Use those observations to discuss overlap between traffic classes and the effect of the selected threshold. Median distances describe geometry; they do not reproduce the MLP or tree decision rule. A feature contribution from the logistic model explains that baseline only.

### Case 3

MLP and tree disagree. Source `Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv`, data-row index 79936, original label `BENIGN`. MLP score 0.784325 at threshold 0.999905; tree score 0.870634 at threshold 0.692778. Distances to the BENIGN and ATTACK training medians in scaled feature space are 3.428 and 11.641.

The accompanying feature table gives original values, training percentiles and exact contributions to the logistic baseline's logit. Use those observations to discuss overlap between traffic classes and the effect of the selected threshold. Median distances describe geometry; they do not reproduce the MLP or tree decision rule. A feature contribution from the logistic model explains that baseline only.
