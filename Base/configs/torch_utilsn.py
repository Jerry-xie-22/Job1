# configs/mag_bert_ablation_overrides.py
ABLATION_OVERRIDES = {
    "label_cons_only": {
        "lr": 1e-5,
        "dropout_prob": 0.3,
    },
    "label_classifier_only": {
        "lr": 1e-5,
        "dropout_prob": 0.3,
    },
    "without_both": {
        "lr": 1e-5,
        "dropout_prob": 0.3,
    },
}