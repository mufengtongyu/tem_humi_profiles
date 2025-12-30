# -*- coding: utf-8 -*-
"""
Inversion.py
包含反演模型的核心算法，包括模型定义、加载、数据预处理和预测逻辑。
"""
import torch
import torch.nn as nn
import numpy as np


# ==============================================================================
# 1. PyTorch模型定义
# ==============================================================================
class ProfileModel(nn.Module):
    def __init__(self, input_size, hidden_size1, hidden_size2, output_size):
        super(ProfileModel, self).__init__()
        self.fc1 = nn.Linear(input_size, hidden_size1)
        self.fc2 = nn.Linear(hidden_size1, hidden_size2)
        self.fc3 = nn.Linear(hidden_size2, output_size)
        self.activation = nn.Tanh()

    def forward(self, x):
        x = self.activation(self.fc1(x))
        x = self.activation(self.fc2(x))
        x = self.fc3(x)
        return x


# ==============================================================================
# 2. 模型加载与预测
# ==============================================================================
def load_model_and_scalers(model_path, model_class, input_size, hidden_sizes, output_size):
    """
    加载PyTorch模型及其关联的scaler。
    :return: (model, input_scaler, output_scalers) or (None, None, None)
    """
    try:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"[Inversion] Loading model '{model_path}' onto device: {device}")

        checkpoint = torch.load(model_path, map_location=device, weights_only=False)

        model = model_class(input_size, hidden_sizes[0], hidden_sizes[1], output_size)
        model.load_state_dict(checkpoint['model_state_dict'])
        model.to(device)
        model.eval()

        print(f"[Inversion] Model '{model_path}' loaded successfully.")
        return model, checkpoint['input_scaler'], checkpoint['output_scalers']
    except FileNotFoundError:
        print(f"[Inversion] Error: Model file not found at '{model_path}'")
        return None, None, None
    except Exception as e:
        print(f"[Inversion] Error loading model '{model_path}': {e}")
        return None, None, None


def predict_profiles(model, input_scaler, output_scalers, new_data):
    """
    使用加载的模型和scaler进行预测。
    """
    device = next(model.parameters()).device

    input_scaled = input_scaler.transform(new_data)
    input_tensor = torch.tensor(input_scaled, dtype=torch.float32).to(device)

    with torch.no_grad():
        normalized_predictions = model(input_tensor).cpu().numpy()

    predictions = np.zeros_like(normalized_predictions)
    for i in range(predictions.shape[1]):
        predictions[:, i] = output_scalers[i].inverse_transform(normalized_predictions[:, i].reshape(-1, 1)).flatten()

    return predictions


# ==============================================================================
# 3. 大气稳定度指数计算
# ==============================================================================
def calculate_stability_indices(humi_profiles, temp_profiles_k, param_td, param_tenv):
    """
    根据温湿度廓线计算大气稳定度指数。
    """
    P1000_IDX, P850_IDX, P700_IDX, P500_IDX = 0, 6, 11, 15

    temp_c = temp_profiles_k - 273.15
    t1000_c, t850_c, t700_c, t500_c = temp_c[:, P1000_IDX], temp_c[:, P850_IDX], temp_c[:, P700_IDX], temp_c[:,
                                                                                                      P500_IDX]
    h1000, h850, h700 = humi_profiles[:, P1000_IDX], humi_profiles[:, P850_IDX], humi_profiles[:, P700_IDX]

    def calc_td(rh, t_c):
        rh_clipped = np.clip(rh, 1e-6, 100)
        alpha = np.log(rh_clipped / 100.0) + (17.27 * t_c) / (param_td + t_c)
        return (param_td * alpha) / (17.27 - alpha)

    td_1000, td_850, td_700 = calc_td(h1000, t1000_c), calc_td(h850, t850_c), calc_td(h700, t700_c)
    hlcl_1000 = 125 * (t1000_c - td_1000) * 0.001
    tlcl_1000 = t1000_c - 9.8 * hlcl_1000
    tenv1_500 = tlcl_1000 - param_tenv * (5.5 - hlcl_1000)
    LI = t500_c - tenv1_500
    TT = t850_c + td_850 - 2 * t500_c
    K = (t850_c - t500_c) + td_850 - (t700_c - td_700)
    hlcl_850 = 125 * (t850_c - td_850) * 0.001
    tlcl_850 = t850_c - 9.8 * hlcl_850
    tenv2_500 = tlcl_850 - 6.5 * (5.5 - (hlcl_850 + 1.5))
    SI = t500_c - tenv2_500

    return np.stack([LI, TT, K, SI], axis=1)

