"""Wilson 계수(Λ12, Λ21)를 최적화로 추정하는 예제 코드.

가정:
- 이성분계(binary mixture)
- 저압 영역에서 수정 라울트 법칙 사용
- 입력 데이터는 (x1, y1) 쌍 (액상/기상 몰분율)
- 온도와 순수성분 포화증기압(Psat)은 주어져 있다고 가정

목적함수:
- 예측 y1과 실험 y1의 제곱오차합(SSE) 최소화
"""

from __future__ import annotations

from dataclasses import dataclass
from math import exp, log
from typing import Iterable, Sequence


@dataclass
class DataPoint:
    x1: float  # liquid mole fraction of component 1
    y1: float  # vapor mole fraction of component 1


def wilson_gamma(x1: float, lambda12: float, lambda21: float) -> tuple[float, float]:
    """Wilson 모델로 activity coefficient (gamma1, gamma2) 계산."""
    x2 = 1.0 - x1

    s1 = x1 + lambda12 * x2
    s2 = x2 + lambda21 * x1

    ln_gamma1 = -log(s1) + 1.0 - (x1 / s1 + lambda21 * x2 / s2)
    ln_gamma2 = -log(s2) + 1.0 - (x2 / s2 + lambda12 * x1 / s1)

    return exp(ln_gamma1), exp(ln_gamma2)


def predict_y1(x1: float, lambda12: float, lambda21: float, p1_sat: float, p2_sat: float) -> float:
    """수정 라울트 법칙으로 y1 예측."""
    x2 = 1.0 - x1
    gamma1, gamma2 = wilson_gamma(x1, lambda12, lambda21)

    p1 = x1 * gamma1 * p1_sat
    p2 = x2 * gamma2 * p2_sat
    return p1 / (p1 + p2)


def objective(
    params_log: tuple[float, float],
    data: Sequence[DataPoint],
    p1_sat: float,
    p2_sat: float,
) -> float:
    """로그-파라미터 공간에서 SSE 계산 (양수 제약 자동 만족)."""
    lambda12 = exp(params_log[0])
    lambda21 = exp(params_log[1])

    sse = 0.0
    for d in data:
        y_pred = predict_y1(d.x1, lambda12, lambda21, p1_sat, p2_sat)
        err = y_pred - d.y1
        sse += err * err
    return sse


def nelder_mead_2d(
    f,
    x0: tuple[float, float],
    step: float = 0.2,
    max_iter: int = 400,
    tol: float = 1e-10,
) -> tuple[tuple[float, float], float]:
    """2차원 전용 간단 Nelder-Mead 구현."""
    alpha, gamma, rho, sigma = 1.0, 2.0, 0.5, 0.5

    simplex = [x0, (x0[0] + step, x0[1]), (x0[0], x0[1] + step)]
    values = [f(p) for p in simplex]

    for _ in range(max_iter):
        order = sorted(range(3), key=lambda i: values[i])
        simplex = [simplex[i] for i in order]
        values = [values[i] for i in order]

        best, second, worst = simplex
        f_best, _, f_worst = values

        # 종료 조건: simplex function spread
        if abs(f_worst - f_best) < tol:
            break

        # centroid of best and second
        centroid = ((best[0] + second[0]) / 2.0, (best[1] + second[1]) / 2.0)

        # reflection
        xr = (
            centroid[0] + alpha * (centroid[0] - worst[0]),
            centroid[1] + alpha * (centroid[1] - worst[1]),
        )
        fr = f(xr)

        if values[0] <= fr < values[1]:
            simplex[2], values[2] = xr, fr
            continue

        if fr < values[0]:
            # expansion
            xe = (
                centroid[0] + gamma * (xr[0] - centroid[0]),
                centroid[1] + gamma * (xr[1] - centroid[1]),
            )
            fe = f(xe)
            if fe < fr:
                simplex[2], values[2] = xe, fe
            else:
                simplex[2], values[2] = xr, fr
            continue

        # contraction
        xc = (
            centroid[0] + rho * (worst[0] - centroid[0]),
            centroid[1] + rho * (worst[1] - centroid[1]),
        )
        fc = f(xc)
        if fc < values[2]:
            simplex[2], values[2] = xc, fc
            continue

        # shrink
        simplex[1] = (
            best[0] + sigma * (simplex[1][0] - best[0]),
            best[1] + sigma * (simplex[1][1] - best[1]),
        )
        simplex[2] = (
            best[0] + sigma * (simplex[2][0] - best[0]),
            best[1] + sigma * (simplex[2][1] - best[1]),
        )
        values[1] = f(simplex[1])
        values[2] = f(simplex[2])

    best_idx = min(range(3), key=lambda i: values[i])
    return simplex[best_idx], values[best_idx]


def fit_wilson_coefficients(
    data: Iterable[DataPoint],
    p1_sat: float,
    p2_sat: float,
    init_lambda12: float = 1.0,
    init_lambda21: float = 1.0,
) -> tuple[float, float, float]:
    """Wilson 계수 추정.

    Returns:
        (lambda12, lambda21, sse)
    """
    data = list(data)

    x0 = (log(init_lambda12), log(init_lambda21))

    def f(params_log: tuple[float, float]) -> float:
        return objective(params_log, data, p1_sat, p2_sat)

    best_log, best_sse = nelder_mead_2d(f, x0=x0)
    lambda12 = exp(best_log[0])
    lambda21 = exp(best_log[1])

    return lambda12, lambda21, best_sse


if __name__ == "__main__":
    # 샘플 데이터 (예시용)
    sample_data = [
        DataPoint(0.10, 0.24),
        DataPoint(0.20, 0.38),
        DataPoint(0.30, 0.49),
        DataPoint(0.40, 0.58),
        DataPoint(0.50, 0.66),
        DataPoint(0.60, 0.73),
        DataPoint(0.70, 0.80),
        DataPoint(0.80, 0.87),
        DataPoint(0.90, 0.94),
    ]

    # 온도에서의 포화증기압 [동일 단위 사용]
    p1_sat = 101.3
    p2_sat = 62.0

    lambda12, lambda21, sse = fit_wilson_coefficients(sample_data, p1_sat, p2_sat)

    print("=== Wilson coefficient fit result ===")
    print(f"Lambda12 = {lambda12:.6f}")
    print(f"Lambda21 = {lambda21:.6f}")
    print(f"SSE      = {sse:.8e}")
