"""Физически-обоснованный бустинг (physics-residual boosting).

Прогноз: ROP_hat = ROP_Soares(WOB, RPM; калибровка на train) * exp(f(x)),
где f — градиентный бустинг или случайный лес, обученный на остатке
log(ROP) - log(ROP_Soares). Признаки f — исходные признаки плюс log(ROP_Soares).
Если физика верна, остаток мал и f решает более простую задачу; если нет,
f способен исправить смещение (слабая форма физического априори).
"""

import numpy as np

import physics


class PhysBoost:
    def __init__(self, base_model, soares_params, ccs, bit_diameter, features):
        self.model = base_model
        self.params = soares_params
        self.ccs = float(ccs)
        self.db = float(bit_diameter)
        self.features = list(features)

    def physics_pred(self, df):
        return physics.soares_rop_numpy(df["wob_kN"].to_numpy(dtype=np.float64),
                                        df["rpm"].to_numpy(dtype=np.float64),
                                        bit_diameter=self.db, rock_strength=self.ccs,
                                        params=self.params)

    def _X(self, df):
        p = self.physics_pred(df)
        return np.column_stack([df[self.features].to_numpy(dtype=np.float64),
                                np.log(np.maximum(p, 1e-6))]), p

    def fit(self, df):
        X, p = self._X(df)
        y = np.log(np.maximum(df["rop_mh"].to_numpy(dtype=np.float64), 1e-6))
        self.model.fit(X, y - np.log(np.maximum(p, 1e-6)))
        return self

    def predict_df(self, df, *args, **kwargs):
        X, p = self._X(df)
        return p * np.exp(self.model.predict(X))
