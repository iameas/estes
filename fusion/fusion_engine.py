import numpy as np


class EstesFusionEngine:

    def __init__(self):
        pass

    def combine(self, clinical_prob, image_prob):

        final_score = (
            0.6 * clinical_prob +
            0.4 * image_prob
        )

        if final_score >= 0.5:
            label = "malignant"
        else:
            label = "benign"

        return {
            "clinical_probability": clinical_prob,
            "image_probability": image_prob,
            "final_probability": final_score,
            "prediction": label
        }