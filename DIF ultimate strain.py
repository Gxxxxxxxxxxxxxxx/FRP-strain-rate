import os
import logging
import warnings

# 【禁言】
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
logging.getLogger('tensorflow').setLevel(logging.ERROR)
import absl.logging

absl.logging.set_verbosity('error')

# 忽略 skopt 评估重复点的无害警告
warnings.filterwarnings('ignore')

import pandas as pd
import numpy as np
import matplotlib as mpl
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, explained_variance_score, make_scorer

from sklearn.neighbors import KNeighborsRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.svm import SVR
import tensorflow as tf
from scikeras.wrappers import KerasRegressor
from tensorflow.keras import Sequential
from tensorflow.keras.layers import Dense, InputLayer, Dropout
from tensorflow.keras.optimizers import Adam

from skopt import BayesSearchCV
from skopt.space import Real, Integer, Categorical

mpl.rcParams['font.sans-serif'] = ['SimHei']
mpl.rcParams['axes.unicode_minus'] = False

# ==========================================
# 1. 数据读取与严谨的预处理
# ==========================================
print("正在加载数据并进行分层抽样")
data = pd.read_excel('e0.xlsx', header=None)
features = data.iloc[:, :-1].values
labels = data.iloc[:, -1].values.reshape(-1, 1)

bins = pd.qcut(labels.flatten(), q=5, labels=False, duplicates='drop')

# 严谨划分：先 Split，再 Fit_Transform
X_train_raw, X_test_raw, y_train_raw, y_test_raw = train_test_split(
    features, labels, test_size=0.2, random_state=42, stratify=bins
)

scaler_x, scaler_y = StandardScaler(), StandardScaler()
X_train = scaler_x.fit_transform(X_train_raw)
X_test = scaler_x.transform(X_test_raw)
y_train = scaler_y.fit_transform(y_train_raw)
y_test = scaler_y.transform(y_test_raw)

print(f"数据划分与归一化成功！训练集: {len(X_train)}, 测试集: {len(X_test)} ✨\n")


# ==========================================
# 2. 评价指标计算工具
# ==========================================
def calculate_all_metrics(y_true_scaled, y_pred_scaled):
    y_true = scaler_y.inverse_transform(y_true_scaled.reshape(-1, 1)).flatten()
    y_pred = scaler_y.inverse_transform(y_pred_scaled.reshape(-1, 1)).flatten()
    epsilon = 1e-10

    return {
        'R2': r2_score(y_true, y_pred),
        'RMSE': np.sqrt(mean_squared_error(y_true, y_pred)),
        'MAE': mean_absolute_error(y_true, y_pred),
        'MAPE (%)': np.mean(np.abs((y_true - y_pred) / (y_true + epsilon))) * 100,
        'VAF (%)': explained_variance_score(y_true, y_pred) * 100
    }


def mae_only(y_true, y_pred):
    yt_inv = scaler_y.inverse_transform(y_true.reshape(-1, 1))
    yp_inv = scaler_y.inverse_transform(y_pred.reshape(-1, 1))
    return mean_absolute_error(yt_inv, yp_inv)


scoring = {'MAE': make_scorer(mae_only, greater_is_better=False)}


# ==========================================
# 3. 结果保存工具
# ==========================================
def save_final_results(bayes_search, model_name):
    # --- A. 提取贝叶斯优化迭代收敛过程 (所有模型适用) ---
    try:
        iter_scores = -bayes_search.cv_results_['mean_test_MAE']
        best_obj_so_far = np.minimum.accumulate(iter_scores)

        convergence_df = pd.DataFrame({
            'Iteration': np.arange(1, len(iter_scores) + 1),
            'Current_MAE': iter_scores,
            'Minimum_MAE_So_Far': best_obj_so_far
        })
        convergence_df.to_excel(f'{model_name}_Bayesian_Convergence.xlsx', index=False)
        print(f"📉 {model_name} 贝叶斯收敛曲线已导出至: {model_name}_Bayesian_Convergence.xlsx")
    except Exception as e:
        print(f"⚠️ 提取贝叶斯过程失败: {e}")

    # --- B. 计算并展示全指标 ---
    best_model = bayes_search.best_estimator_
    train_perf = calculate_all_metrics(y_train, best_model.predict(X_train))
    test_perf = calculate_all_metrics(y_test, best_model.predict(X_test))

    print(f"\n🏆 【{model_name}】 最优参数 {bayes_search.best_params_}：")
    perf_summary = pd.DataFrame({'训练集': train_perf, '测试集': test_perf})
    print(perf_summary)
    perf_summary.to_excel(f'{model_name}_final_performance.xlsx')

    # --- C. 保存预测值对比表 (可用于画 True vs Predict 散点图) ---
    y_train_pred = scaler_y.inverse_transform(best_model.predict(X_train).reshape(-1, 1))
    y_test_pred = scaler_y.inverse_transform(best_model.predict(X_test).reshape(-1, 1))
    pd.concat([
        pd.DataFrame(
            {'True_Train': scaler_y.inverse_transform(y_train).flatten(), 'Pred_Train': y_train_pred.flatten()}),
        pd.DataFrame({'True_Test': scaler_y.inverse_transform(y_test).flatten(), 'Pred_Test': y_test_pred.flatten()})
    ], axis=1).to_excel(f'{model_name}_predictions_compare.xlsx', index=False)

    print(f"✅ {model_name} 的最终结果报表已生成！")


# ==========================================
# 4. 模型运行模块
# ==========================================
n_iters = 30  # 统一设定迭代次数


def run_knn():
    print("\n🚀 正在运行 KNN (贝叶斯优化)...")
    param_space = {'n_neighbors': Integer(2, 15), 'weights': Categorical(['uniform'])}
    bs = BayesSearchCV(KNeighborsRegressor(), param_space, n_iter=n_iters, cv=10, scoring=scoring, refit='MAE',
                       n_jobs=-1, random_state=42)
    bs.fit(X_train, y_train.ravel())
    save_final_results(bs, "KNN")


def run_rf():
    print("\n🚀 正在运行 Random forest (贝叶斯优化)...")
    param_space = {
        'n_estimators': Categorical([100, 200, 300, 400, 500]),
        'min_samples_split': Categorical([2, 4, 6, 8, 10]),
        'min_samples_leaf': Categorical([1, 2, 3, 4, 5]),
        'max_depth': Categorical([5, 10, 15, 20, 25])
    }
    bs = BayesSearchCV(RandomForestRegressor(random_state=42), param_space, n_iter=n_iters, cv=10, scoring=scoring,
                       refit='MAE', n_jobs=-1, random_state=42)
    bs.fit(X_train, y_train.ravel())
    save_final_results(bs, "Random_forest")


def run_svr():
    print("\n🚀 正在运行 SVR (贝叶斯优化)...")
    param_space = {
        'C': Categorical([1e-2, 1e-1, 1, 10, 100, 1000]),
        'gamma': Categorical([1e-4, 1e-3, 1e-2, 1e-1, 1, 10, 100, 500])
    }
    bs = BayesSearchCV(SVR(kernel='rbf'), param_space, n_iter=n_iters, cv=10, scoring=scoring, refit='MAE', n_jobs=-1,
                       random_state=42)
    bs.fit(X_train, y_train.ravel())
    save_final_results(bs, "SVR")


def run_ann():
    print("\n🚀 正在运行 ANN (贝叶斯优化)...")

    def mae_loss(y_true, y_pred):
        m, s = tf.constant(scaler_y.mean_[0], tf.float32), tf.constant(scaler_y.scale_[0], tf.float32)
        return tf.reduce_mean(tf.abs((y_true * s + m) - (y_pred * s + m)))

    def build_fn(n_neurons=32):
        model = Sequential([
            InputLayer(input_shape=[X_train.shape[1]]),
            Dense(n_neurons, activation='relu'),
            Dropout(0.4),
            Dense(1)
        ])
        model.compile(loss=mae_loss, optimizer=Adam(learning_rate=0.002))
        return model

    ann_wrapper = KerasRegressor(build_fn=build_fn, n_neurons=32, verbose=0)

    param_space = {
        'n_neurons': Categorical([16, 32, 64, 128]),
        'epochs': Integer(200, 600),
        'batch_size': Categorical([16, 32])
    }

    bs = BayesSearchCV(ann_wrapper, param_space, n_iter=20, cv=5, scoring=scoring, refit='MAE', n_jobs=-1,
                       random_state=48)

    # ✨ 必须传入 validation_data 才能记录验证集的 Loss 曲线
    bs.fit(X_train, y_train, validation_data=(X_test, y_test))

    # ✨ 提取神经网络底层训练历史记录，导出给 Origin 画防过拟合图
    try:
        best_history = bs.best_estimator_.history_
        history_df = pd.DataFrame({
            'Epoch': range(1, len(best_history['loss']) + 1),
            'Train_Loss (MAE)': best_history['loss'],
            'Val_Loss (MAE)': best_history['val_loss']
        })
        history_df.to_excel('ANN_Learning_Curve.xlsx', index=False)
        print("📈 ANN 专属学习曲线已导出至: ANN_Learning_Curve.xlsx")
    except Exception as e:
        print(f"⚠️ 导出学习曲线失败: {e}")

    save_final_results(bs, "ANN")


# ==========================================
# 5. 主程序启动
# ==========================================
if __name__ == "__main__":
    run_knn()
    run_rf()
    run_svr()
    run_ann()

    print("\n🎉 所有任务已圆满完成！")