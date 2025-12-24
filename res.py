import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats
from scipy.optimize import curve_fit
import statsmodels.api as sm
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
import warnings

warnings.filterwarnings('ignore')

years = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14])
demand = np.array([3201, 3192, 3156, 3364, 3489, 3587, 3648, 3475, 3481, 3579, 3543, 3685, 3701, 3966])
df = pd.DataFrame({'Year': years, 'Demand': demand})
print("=" * 70)
print("1. ИСХОДНЫЕ ДАННЫЕ")
print("=" * 70)
print(df.to_string(index=False))
print()
print("2. ОСНОВНЫЕ СТАТИСТИЧЕСКИЕ ХАРАКТЕРИСТИКИ")
print("=" * 70)
stats_dict = {
    'Среднее': np.mean(demand),
    'Медиана': np.median(demand),
    'Стандартное отклонение': np.std(demand, ddof=1),
    'Дисперсия': np.var(demand, ddof=1),
    'Минимум': np.min(demand),
    'Максимум': np.max(demand),
    'Размах': np.max(demand) - np.min(demand),
    'Коэффициент вариации': (np.std(demand, ddof=1) / np.mean(demand)) * 100,
    'Асимметрия': stats.skew(demand),
    'Эксцесс': stats.kurtosis(demand)
}
for key, value in stats_dict.items():
    print(f"{key}: {value:.2f}")
print()
shapiro_stat, shapiro_p = stats.shapiro(demand)
print(f"3. ТЕСТ ШАПИРО-УИЛКА НА НОРМАЛЬНОСТЬ")
print("=" * 70)
print(f"Статистика: {shapiro_stat:.4f}")
print(f"p-value: {shapiro_p:.4f}")
if shapiro_p > 0.05:
    print("Вывод: Нет оснований отвергать гипотезу о нормальности распределения")
else:
    print("Вывод: Распределение значимо отличается от нормального")
print()
print("4. АНАЛИЗ ВРЕМЕННОГО РЯДА")
print("=" * 70)
def calculate_acf(data, max_lag=None):
    n = len(data)
    if max_lag is None:
        max_lag = min(n - 1, 10)
    mean = np.mean(data)
    acf_values = []
    for lag in range(max_lag + 1):
        if lag == 0:
            acf = 1.0
        else:
            numerator = sum((data[i] - mean) * (data[i - lag] - mean) for i in range(lag, n))
            denominator = sum((data[i] - mean) ** 2 for i in range(n))
            acf = numerator / denominator if denominator != 0 else 0
        acf_values.append(acf)
    return np.array(acf_values)
def calculate_pacf(data, max_lag=7):
    n = len(data)
    pacf_values = [1.0]  # PACF(0) = 1
    for lag in range(1, min(max_lag + 1, n)):
        if lag == 1:
            pacf = np.corrcoef(data[1:], data[:-1])[0, 1]
        else:
            X = sm.add_constant(np.column_stack([np.roll(data, i)[lag:] for i in range(1, lag)]))
            y = data[lag:]
            model = sm.OLS(y, X).fit()
            pacf = model.params[-1]
        pacf_values.append(pacf)
    return np.array(pacf_values[:max_lag + 1])
acf = calculate_acf(demand, max_lag=7)
pacf = calculate_pacf(demand, max_lag=7)
print("Автокорреляционная функция (ACF):")
for lag, value in enumerate(acf):
    print(f"  Лаг {lag}: {value:.4f}")
print()
print("Частная автокорреляционной функция (PACF):")
for lag, value in enumerate(pacf):
    print(f"  Лаг {lag}: {value:.4f}")
print()
print("5. СТАТИСТИЧЕСКИЕ ТЕСТЫ")
print("=" * 70)
tau, p_value = stats.kendalltau(years, demand)
print(f"Тест Кендалла на наличие тренда:")
print(f"  Статистика τ: {tau:.4f}")
print(f"  p-value: {p_value:.4f}")
if p_value < 0.05:
    print(f"  Вывод: Существует статистически значимый тренд")
    if tau > 0:
        print(f"  Направление тренда: положительный (рост)")
    else:
        print(f"  Направление тренда: отрицательный (снижение)")
else:
    print(f"  Вывод: Нет статистически значимого тренда")
print()
print("Анализ возможной сезонности:")
if len(demand) >= 8:
    mid = len(demand) // 2
    first_half = demand[:mid]
    second_half = demand[mid:]
    t_stat, p_val = stats.ttest_ind(first_half, second_half)
    print(f"  Сравнение первой и второй половины ряда:")
    print(f"  Среднее первой половины: {np.mean(first_half):.2f}")
    print(f"  Среднее второй половины: {np.mean(second_half):.2f}")
    print(f"  t-статистика: {t_stat:.4f}, p-value: {p_val:.4f}")
    if p_val < 0.05:
        print("  Вывод: Существует значимое различие между половинами ряда")
    else:
        print("  Вывод: Нет значимого различия между половинами ряда")
print()
print("6. ГРАФИЧЕСКИЙ АНАЛИЗ")
print("=" * 70)
plt.figure(figsize=(10, 6))
plt.plot(years, demand, 'bo-', linewidth=2, markersize=8)
plt.title('Исходный временной ряд спроса', fontsize=16, fontweight='bold')
plt.xlabel('Год')
plt.ylabel('Спрос')
plt.grid(True, alpha=0.3)
plt.xticks(years)
plt.tight_layout()
plt.show()
plt.figure(figsize=(10, 6))
stats.probplot(demand, dist="norm", plot=plt)
plt.title('Q-Q plot для проверки нормальности', fontsize=16, fontweight='bold')
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()
plt.figure(figsize=(12, 8))
plt.subplot(2, 1, 1)
lags_acf = np.arange(len(acf))
markerline, stemlines, baseline = plt.stem(lags_acf, acf, linefmt='b-', markerfmt='bo')
plt.setp(stemlines, linewidth=1.5)
plt.setp(markerline, markersize=6)
plt.axhline(y=0, color='black', linewidth=0.5)
conf_int = 1.96 / np.sqrt(len(demand))
plt.axhline(y=conf_int, color='red', linestyle='--', linewidth=0.8,
            label=f'95% дов. интервал (±{conf_int:.3f})')
plt.axhline(y=-conf_int, color='red', linestyle='--', linewidth=0.8)
plt.title('Автокорреляционная функция (ACF)', fontsize=14, fontweight='bold')
plt.xlabel('Лаг')
plt.ylabel('ACF')
plt.legend()
plt.grid(True, alpha=0.3)
plt.xticks(lags_acf)
plt.subplot(2, 1, 2)
lags_pacf = np.arange(len(pacf))
markerline2, stemlines2, baseline2 = plt.stem(lags_pacf, pacf, linefmt='g-', markerfmt='go')
plt.setp(stemlines2, linewidth=1.5)
plt.setp(markerline2, markersize=6)
plt.axhline(y=0, color='black', linewidth=0.5)
plt.axhline(y=conf_int, color='red', linestyle='--', linewidth=0.8,
            label=f'95% дов. интервал (±{conf_int:.3f})')
plt.axhline(y=-conf_int, color='red', linestyle='--', linewidth=0.8)
plt.title('Частная автокорреляционная функция (PACF)', fontsize=14, fontweight='bold')
plt.xlabel('Лаг')
plt.ylabel('PACF')
plt.legend()
plt.grid(True, alpha=0.3)
plt.xticks(lags_pacf)
plt.suptitle('Анализ автокорреляционных функций', fontsize=16, fontweight='bold')
plt.tight_layout()
plt.show()
print("7. ПОСТРОЕНИЕ РЕГРЕССИОННЫХ МОДЕЛЕЙ")
print("=" * 70)
SST = np.sum((demand - np.mean(demand)) ** 2)
print("7.1 ЛИНЕЙНАЯ РЕГРЕССИЯ (МНК)")
print("-" * 40)
X_lin = np.vstack([np.ones_like(years), years]).T
beta_lin = np.linalg.inv(X_lin.T @ X_lin) @ X_lin.T @ demand
y_pred_lin = X_lin @ beta_lin
residuals_lin = demand - y_pred_lin
print(f"Уравнение модели: y = {beta_lin[0]:.2f} + {beta_lin[1]:.2f} * x")
print(f"Параметры: β0 = {beta_lin[0]:.4f}, β1 = {beta_lin[1]:.4f}")
SSR_lin = np.sum((y_pred_lin - np.mean(demand)) ** 2)  
SSE_lin = np.sum(residuals_lin ** 2)  
R2_lin = 1 - SSE_lin / SST
R2_adj_lin = 1 - (SSE_lin / (len(demand) - 2)) / (SST / (len(demand) - 1))
MSE_lin = SSE_lin / (len(demand) - 2)
RMSE_lin = np.sqrt(MSE_lin)
MAE_lin = np.mean(np.abs(residuals_lin))
print(f"Коэффициент детерминации R²: {R2_lin:.4f}")
print(f"Скорректированный R²: {R2_adj_lin:.4f}")
print(f"Среднеквадратичная ошибка (MSE): {MSE_lin:.2f}")
print(f"Среднеквадратичное отклонение (RMSE): {RMSE_lin:.2f}")
print(f"Средняя абсолютная ошибка (MAE): {MAE_lin:.2f}")
print()
print("7.2 ПОЛИНОМИАЛЬНАЯ РЕГРЕССИЯ 2-й СТЕПЕНИ")
print("-" * 40)
X_poly = np.vstack([np.ones_like(years), years, years ** 2]).T
beta_poly = np.linalg.inv(X_poly.T @ X_poly) @ X_poly.T @ demand
y_pred_poly = X_poly @ beta_poly
residuals_poly = demand - y_pred_poly
print(f"Уравнение модели: y = {beta_poly[0]:.2f} + {beta_poly[1]:.2f} * x + {beta_poly[2]:.2f} * x²")
print(f"Параметры: β0 = {beta_poly[0]:.4f}, β1 = {beta_poly[1]:.4f}, β2 = {beta_poly[2]:.4f}")
SSE_poly = np.sum(residuals_poly ** 2)
R2_poly = 1 - SSE_poly / SST
R2_adj_poly = 1 - (SSE_poly / (len(demand) - 3)) / (SST / (len(demand) - 1))
MSE_poly = SSE_poly / (len(demand) - 3)
RMSE_poly = np.sqrt(MSE_poly)
MAE_poly = np.mean(np.abs(residuals_poly))
print(f"Коэффициент детерминации R²: {R2_poly:.4f}")
print(f"Скорректированный R²: {R2_adj_poly:.4f}")
print(f"Среднеквадратичная ошибка (MSE): {MSE_poly:.2f}")
print(f"Среднеквадратичное отклонение (RMSE): {RMSE_poly:.2f}")
print(f"Средняя абсолютная ошибка (MAE): {MAE_poly:.2f}")
print()
print("7.3 ПОЛИНОМИАЛЬНАЯ РЕГРЕССИЯ 3-й СТЕПЕНИ")
print("-" * 40)
X_poly3 = np.vstack([np.ones_like(years), years, years ** 2, years ** 3]).T
beta_poly3 = np.linalg.inv(X_poly3.T @ X_poly3) @ X_poly3.T @ demand
y_pred_poly3 = X_poly3 @ beta_poly3
residuals_poly3 = demand - y_pred_poly3
print(
    f"Уравнение модели: y = {beta_poly3[0]:.2f} + {beta_poly3[1]:.2f} * x + {beta_poly3[2]:.2f} * x² + {beta_poly3[3]:.2f} * x³")
print(
    f"Параметры: β0 = {beta_poly3[0]:.4f}, β1 = {beta_poly3[1]:.4f}, β2 = {beta_poly3[2]:.4f}, β3 = {beta_poly3[3]:.4f}")
SSE_poly3 = np.sum(residuals_poly3 ** 2)
R2_poly3 = 1 - SSE_poly3 / SST
R2_adj_poly3 = 1 - (SSE_poly3 / (len(demand) - 4)) / (SST / (len(demand) - 1))
MSE_poly3 = SSE_poly3 / (len(demand) - 4)
RMSE_poly3 = np.sqrt(MSE_poly3)
MAE_poly3 = np.mean(np.abs(residuals_poly3))
print(f"Коэффициент детерминации R²: {R2_poly3:.4f}")
print(f"Скорректированный R²: {R2_adj_poly3:.4f}")
print(f"Среднеквадратичная ошибка (MSE): {MSE_poly3:.2f}")
print(f"Среднеквадратичное отклонение (RMSE): {RMSE_poly3:.2f}")
print(f"Средняя абсолютная ошибка (MAE): {MAE_poly3:.2f}")
print()
print("7.4 НЕЛИНЕЙНАЯ РЕГРЕССИЯ (логарифмическая)")
print("-" * 40)
def log_func(x, a, b):
    return a + b * np.log(x)
try:
    params_log, params_covariance = curve_fit(log_func, years, demand, p0=[3000, 100], maxfev=5000)
    y_pred_log = log_func(years, *params_log)
    residuals_log = demand - y_pred_log
    print(f"Уравнение модели: y = {params_log[0]:.2f} + {params_log[1]:.2f} * ln(x)")
    print(f"Параметры: a = {params_log[0]:.4f}, b = {params_log[1]:.4f}")
    SSE_log = np.sum(residuals_log ** 2)
    R2_log = 1 - SSE_log / SST
    R2_adj_log = 1 - (SSE_log / (len(demand) - 2)) / (SST / (len(demand) - 1))
    MSE_log = SSE_log / (len(demand) - 2)
    RMSE_log = np.sqrt(MSE_log)
    MAE_log = np.mean(np.abs(residuals_log))
    print(f"Коэффициент детерминации R²: {R2_log:.4f}")
    print(f"Скорректированный R²: {R2_adj_log:.4f}")
    print(f"Среднеквадратичная ошибка (MSE): {MSE_log:.2f}")
    print(f"Среднеквадратичное отклонение (RMSE): {RMSE_log:.2f}")
    print(f"Средняя абсолютная ошибка (MAE): {MAE_log:.2f}")
except RuntimeError as e:
    print(f"Ошибка при подгонке логарифмической модели: {e}")
    y_pred_log = None
    residuals_log = None
print()
print("8. СРАВНИТЕЛЬНЫЙ АНАЛИЗ МОДЕЛЕЙ")
print("=" * 70)
comparison_data = []
comparison_data.append(["Линейная", R2_lin, R2_adj_lin, MSE_lin, RMSE_lin, MAE_lin])
comparison_data.append(["Полиномиальная (2-я степень)", R2_poly, R2_adj_poly, MSE_poly, RMSE_poly, MAE_poly])
comparison_data.append(["Полиномиальная (3-я степень)", R2_poly3, R2_adj_poly3, MSE_poly3, RMSE_poly3, MAE_poly3])
if y_pred_log is not None:
    comparison_data.append(["Логарифмическая", R2_log, R2_adj_log, MSE_log, RMSE_log, MAE_log])
comparison_df = pd.DataFrame(comparison_data,
                             columns=["Модель", "R²", "Скорректированный R²", "MSE", "RMSE", "MAE"])
print(comparison_df.to_string(index=False))
print()
if y_pred_log is not None:
    r2_adj_values = [R2_adj_lin, R2_adj_poly, R2_adj_poly3, R2_adj_log]
    model_names = ["Линейная", "Полиномиальная (2-я степень)", "Полиномиальная (3-я степень)", "Логарифмическая"]
else:
    r2_adj_values = [R2_adj_lin, R2_adj_poly, R2_adj_poly3]
    model_names = ["Линейная", "Полиномиальная (2-я степень)", "Полиномиальная (3-я степень)"]
best_model_idx = np.argmax(r2_adj_values)
best_model_name = model_names[best_model_idx]
print(f"Наилучшая модель (по скорректированному R²): {best_model_name}")
print(f"Скорректированный R² лучшей модели: {r2_adj_values[best_model_idx]:.4f}")
print()
print("9. ДИАГНОСТИКА ОСТАТКОВ ЛУЧШЕЙ МОДЕЛИ")
print("=" * 70)
if best_model_idx == 0:
    residuals = residuals_lin
    model_name = "Линейная"
    y_pred = y_pred_lin
elif best_model_idx == 1:
    residuals = residuals_poly
    model_name = "Полиномиальная (2-я степень)"
    y_pred = y_pred_poly
elif best_model_idx == 2:
    residuals = residuals_poly3
    model_name = "Полиномиальная (3-я степень)"
    y_pred = y_pred_poly3
else:
    residuals = residuals_log
    model_name = "Логарифмическая"
    y_pred = y_pred_log
print(f"Анализ остатков для модели: {model_name}")
print("-" * 40)
print("9.1 ПРОВЕРКА НА НОРМАЛЬНОСТЬ ОСТАТКОВ")
res_shapiro_stat, res_shapiro_p = stats.shapiro(residuals)
print(f"Тест Шапиро-Уилка: статистика = {res_shapiro_stat:.4f}, p-value = {res_shapiro_p:.4f}")
ks_stat, ks_p = stats.kstest(residuals, 'norm', args=(np.mean(residuals), np.std(residuals, ddof=1)))
print(f"Тест Колмогорова-Смирнова: статистика = {ks_stat:.4f}, p-value = {ks_p:.4f}")
if res_shapiro_p > 0.05:
    print("Вывод: Остатки распределены нормально (нет оснований отвергать H0)")
else:
    print("Вывод: Остатки распределены ненормально (H0 отвергается)")
print()
print("9.2 ПРОВЕРКА НА АВТОКОРРЕЛЯЦИЮ ОСТАТКОВ")
def durbin_watson(residuals):
    diff = np.diff(residuals)
    dw = np.sum(diff ** 2) / np.sum(residuals ** 2)
    return dw
dw_stat = durbin_watson(residuals)
print(f"Статистика Дарбина-Уотсона: {dw_stat:.4f}")
if dw_stat < 1.5:
    print("Вывод: Присутствует положительная автокорреляция остатков")
elif dw_stat > 2.5:
    print("Вывод: Присутствует отрицательная автокорреляция остатков")
else:
    print("Вывод: Автокорреляция остатков отсутствует (независимость остатков)")
print()
print("9.3 ПРОВЕРКА НА ГОМОСКЕДАСТИЧНОСТЬ ОСТАТКОВ")
def goldfeld_quandt_test(residuals, x, alpha=0.05):
    n = len(residuals)
    idx_sorted = np.argsort(x)
    residuals_sorted = residuals[idx_sorted]
    exclude = n // 3
    n1 = (n - exclude) // 2
    n2 = n1
    var1 = np.var(residuals_sorted[:n1], ddof=1)
    var2 = np.var(residuals_sorted[-n2:], ddof=1)
    F_stat = var2 / var1 if var2 > var1 else var1 / var2
    df1 = n1 - 1
    df2 = n2 - 1
    F_crit = stats.f.ppf(1 - alpha / 2, df1, df2)
    return F_stat, F_crit, var1, var2
F_stat, F_crit, var1, var2 = goldfeld_quandt_test(residuals, years)
print(f"Дисперсия остатков (первая группа): {var1:.2f}")
print(f"Дисперсия остатков (третья группа): {var2:.2f}")
print(f"F-статистика: {F_stat:.4f}")
print(f"Критическое значение F (α=0.05): {F_crit:.4f}")
if F_stat < F_crit:
    print("Вывод: Гомоскедастичность не отвергается (дисперсии постоянны)")
else:
    print("Вывод: Присутствует гетероскедастичность (дисперсии непостоянны)")
print()
print("10. ГРАФИЧЕСКОЕ ПРЕДСТАВЛЕНИЕ РЕЗУЛЬТАТОВ")
print("=" * 70)
plt.figure(figsize=(12, 7))
plt.plot(years, demand, 'ko-', linewidth=2, markersize=8, label='Фактические данные')
plt.plot(years, y_pred_lin, 'r--', linewidth=1.5, alpha=0.7,
         label=f'Линейная (R²={R2_lin:.3f})')
x_cont = np.linspace(1, 14, 100)
y_poly_cont = beta_poly[0] + beta_poly[1] * x_cont + beta_poly[2] * x_cont ** 2
plt.plot(x_cont, y_poly_cont, 'g-.', linewidth=1.5, alpha=0.7,
         label=f'Полиномиальная 2-й ст. (R²={R2_poly:.3f})')
y_poly3_cont = beta_poly3[0] + beta_poly3[1] * x_cont + beta_poly3[2] * x_cont ** 2 + beta_poly3[3] * x_cont ** 3
plt.plot(x_cont, y_poly3_cont, 'm:', linewidth=1.5, alpha=0.7,
         label=f'Полиномиальная 3-й ст. (R²={R2_poly3:.3f})')
if y_pred_log is not None:
    y_log_cont = log_func(x_cont, *params_log)
    plt.plot(x_cont, y_log_cont, 'c--', linewidth=1.5, alpha=0.7,
             label=f'Логарифмическая (R²={R2_log:.3f})')
if best_model_idx == 0:
    plt.plot(years, y_pred_lin, 'r-', linewidth=3, label='Лучшая модель', zorder=10)
elif best_model_idx == 1:
    plt.plot(x_cont, y_poly_cont, 'g-', linewidth=3, label='Лучшая модель', zorder=10)
elif best_model_idx == 2:
    plt.plot(x_cont, y_poly3_cont, 'm-', linewidth=3, label='Лучшая модель', zorder=10)
else:
    if y_pred_log is not None:
        plt.plot(x_cont, y_log_cont, 'c-', linewidth=3, label='Лучшая модель', zorder=10)
plt.title(f'Фактические данные и регрессионные модели\n(Лучшая модель: {model_name})',
          fontsize=14, fontweight='bold')
plt.xlabel('Год')
plt.ylabel('Спрос')
plt.legend(loc='upper left', fontsize=9)
plt.grid(True, alpha=0.3)
plt.xticks(years)
plt.tight_layout()
plt.show()
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle(f'Анализ остатков модели ({model_name})', fontsize=14, fontweight='bold')
ax1.plot(years, residuals, 'ro-', linewidth=2, markersize=8)
ax1.axhline(y=0, color='black', linestyle='-', linewidth=1)
ax1.fill_between(years, -2 * np.std(residuals), 2 * np.std(residuals),
                 alpha=0.2, color='gray', label='±2σ')
ax1.set_title(f'Остатки модели ({model_name})')
ax1.set_xlabel('Год')
ax1.set_ylabel('Остатки')
ax1.legend()
ax1.grid(True, alpha=0.3)
ax1.set_xticks(years)
ax2.hist(residuals, bins=5, edgecolor='black', alpha=0.7, density=True)
x_norm = np.linspace(np.min(residuals), np.max(residuals), 100)
pdf_norm = stats.norm.pdf(x_norm, np.mean(residuals), np.std(residuals, ddof=1))
ax2.plot(x_norm, pdf_norm, 'r-', linewidth=2, label='Нормальное распределение')
ax2.set_title('Распределение остатков')
ax2.set_xlabel('Остатки')
ax2.set_ylabel('Плотность')
ax2.legend()
ax2.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()
plt.figure(figsize=(10, 6))
stats.probplot(residuals, dist="norm", plot=plt)
plt.title('Q-Q plot остатков', fontsize=14, fontweight='bold')
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()
plt.figure(figsize=(10, 6))
plt.scatter(y_pred, residuals, c='blue', s=50, alpha=0.7)
plt.axhline(y=0, color='black', linestyle='-', linewidth=1)
plt.title('Остатки vs. Предсказанные значения', fontsize=14, fontweight='bold')
plt.xlabel('Предсказанные значения')
plt.ylabel('Остатки')
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()
plt.figure(figsize=(10, 6))
plot_acf(residuals, lags=min(7, len(residuals) - 1))
plt.title('Автокорреляция остатков', fontsize=14, fontweight='bold')
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()
print("11. ПРОГНОЗ НА 15-Й И 16-Й ГОДЫ")
print("=" * 70)
years_forecast = [15, 16]
if best_model_idx == 0: 
    forecasts = [beta_lin[0] + beta_lin[1] * year for year in years_forecast]
    forecast_eq = f"{beta_lin[0]:.2f} + {beta_lin[1]:.2f} * year"
elif best_model_idx == 1: 
    forecasts = [beta_poly[0] + beta_poly[1] * year + beta_poly[2] * year ** 2 for year in years_forecast]
    forecast_eq = f"{beta_poly[0]:.2f} + {beta_poly[1]:.2f} * year + {beta_poly[2]:.2f} * year²"
elif best_model_idx == 2: 
    forecasts = [beta_poly3[0] + beta_poly3[1] * year + beta_poly3[2] * year ** 2 + beta_poly3[3] * year ** 3 for year
                 in years_forecast]
    forecast_eq = f"{beta_poly3[0]:.2f} + {beta_poly3[1]:.2f} * year + {beta_poly3[2]:.2f} * year² + {beta_poly3[3]:.2f} * year³"
else: 
    forecasts = [log_func(year, *params_log) for year in years_forecast]
    forecast_eq = f"{params_log[0]:.2f} + {params_log[1]:.2f} * ln(year)"
print(f"Прогноз спроса с использованием модели: {model_name}")
print(f"Уравнение модели: {forecast_eq}")
print()
for i, year in enumerate(years_forecast):
    print(f"Прогноз спроса на {year}-й год: {forecasts[i]:.2f}")
residual_std = np.std(residuals, ddof=1)
confidence_level = 0.95
t_value = stats.t.ppf(1 - (1 - confidence_level) / 2, len(residuals) - 2)
print(f"\nДоверительные интервалы прогноза ({confidence_level * 100:.0f}%):")
for i, year in enumerate(years_forecast):
    se_forecast = residual_std * np.sqrt(1 + 1 / len(residuals))
    margin_of_error = t_value * se_forecast
    print(f"\n{year}-й год:")
    print(f"  Прогнозируемое значение: {forecasts[i]:.2f}")
    print(f"  Нижняя граница: {forecasts[i] - margin_of_error:.2f}")
    print(f"  Верхняя граница: {forecasts[i] + margin_of_error:.2f}")
    print(f"  Ширина интервала: {2 * margin_of_error:.2f}")
print("\n" + "=" * 70)
print("12. ВЫВОДЫ И РЕКОМЕНДАЦИИ")
print("=" * 70)
print("1. Анализ исходных данных показал:")
print(f"   - Средний спрос: {np.mean(demand):.2f}")
print(f"   - Общий тренд: {'рост' if beta_lin[1] > 0 else 'снижение'} (коэф. линейного тренда: {beta_lin[1]:.2f})")
print(f"   - Изменчивость: коэффициент вариации = {stats_dict['Коэффициент вариации']:.2f}%")
print(f"   - Распределение: {'нормальное' if shapiro_p > 0.05 else 'ненормальное'}")
print("\n2. Сравнение моделей:")
print(f"   - Лучшая модель: {model_name}")
print(f"   - Объясненная дисперсия (R²): {comparison_df.iloc[best_model_idx]['R²']:.3f}")
print(f"   - Скорректированный R²: {comparison_df.iloc[best_model_idx]['Скорректированный R²']:.3f}")
print(f"   - Точность прогноза (RMSE): {comparison_df.iloc[best_model_idx]['RMSE']:.2f}")
print("\n3. Диагностика остатков лучшей модели:")
print(f"   - Нормальность: {'соответствует' if res_shapiro_p > 0.05 else 'не соответствует'}")
print(f"   - Автокорреляция: {'отсутствует' if 1.5 < dw_stat < 2.5 else 'присутствует'}")
print(f"   - Гомоскедастичность: {'соответствует' if F_stat < F_crit else 'не соответствует'}")
print("\n4. Прогнозные значения:")
for i, year in enumerate(years_forecast):
    print(f"   - {year}-й год: {forecasts[i]:.2f}")
print("\n5. Рекомендации:")
print("   - Учитывая относительно высокий R² лучшей модели, ее можно использовать для краткосрочного прогнозирования")
print("   - Для повышения точности рекомендуется сбор дополнительных данных")
print("   - Рассмотреть возможность включения внешних факторов, влияющих на спрос")
print("   - Периодически переоценивать модель по мере поступления новых данных")
print("   - Для долгосрочного прогнозирования рекомендуется использовать методы, учитывающие насыщение рынка")
print("\n" + "=" * 70)
print("АНАЛИЗ ЗАВЕРШЕН")
print("=" * 70)
