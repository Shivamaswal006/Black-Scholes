#include <stdio.h>
#include <math.h>

int main() {
    double S_spot, K, days, vol_pct, rate_pct;

    printf("=== Black-Scholes PDE Solver (Explicit FDM) ===\n");
    printf("Enter Spot Price (S)      : ");
    scanf("%lf", &S_spot);
    printf("Enter Strike Price (K)    : ");
    scanf("%lf", &K);
    printf("Enter Days to Expiry      : ");
    scanf("%lf", &days);
    printf("Enter Volatility (%%)      : ");
    scanf("%lf", &vol_pct);
    printf("Enter Interest Rate (%%)   : ");
    scanf("%lf", &rate_pct);

    if (days < 1.0) days = 1.0;

    double T = days / 365.0;
    double sigma = vol_pct / 100.0;
    double r = rate_pct / 100.0;

    // Higher spatial resolution (M = 300) for silky-smooth curves
    int M = 300;
    double S_max = 2.0 * fmax(S_spot, K);
    double dS = S_max / M;

    // Automatic numerical stability guard (rounded to multiple of 10)
    int N = 5000;
    int min_N = (int)(2.0 * T * (sigma * sigma * M * M + r)) + 100;
    if (min_N > N) {
        N = ((min_N / 10) + 1) * 10;
    }
    double dt = T / N;
    int snap_step = N / 10; // Save 11 smooth time slices for 3D surface

    double V_tomorrow[301] = {0};
    double V_today[301] = {0};
    double Theta_arr[301] = {0};

    int i, j;
    double S, t_rem, A, B, C;

    FILE *fpar = fopen("params.csv", "w");
    fprintf(fpar, "Spot,Strike,Days,Vol,Rate\n%.2f,%.2f,%.2f,%.2f,%.2f\n",
            S_spot, K, days, vol_pct, rate_pct);
    fclose(fpar);

    FILE *fevo = fopen("evolution.csv", "w");
    fprintf(fevo, "TimeRemaining,S,V\n");

    // 1. Expiration Payoff (t = T)
    for (i = 0; i <= M; i++) {
        S = i * dS;
        V_tomorrow[i] = fmax(S - K, 0.0);
        fprintf(fevo, "%.6f,%.2f,%.4f\n", 0.0, S, V_tomorrow[i]);
    }

    // 2. Backward Time Loop
    for (j = N - 1; j >= 0; j--) {
        t_rem = T - (j * dt);

        V_today[0] = 0.0;
        V_today[M] = S_max - K * exp(-r * t_rem);

        for (i = 1; i < M; i++) {
            A = 0.5 * dt * (sigma * sigma * i * i - r * i);
            B = 1.0 - dt * (sigma * sigma * i * i + r);
            C = 0.5 * dt * (sigma * sigma * i * i + r * i);

            V_today[i] = A * V_tomorrow[i - 1] + B * V_tomorrow[i] + C * V_tomorrow[i + 1];
        }

        if (j == 0) {
            for (i = 1; i < M; i++) {
                Theta_arr[i] = ((V_tomorrow[i] - V_today[i]) / dt) / 365.0;
            }
        }

        if (j % snap_step == 0) {
            for (i = 0; i <= M; i++) {
                fprintf(fevo, "%.6f,%.2f,%.4f\n", t_rem, i * dS, V_today[i]);
            }
        }

        for (i = 0; i <= M; i++) {
            V_tomorrow[i] = V_today[i];
        }
    }
    fclose(fevo);

    // 3. Save Grid + Greeks + Put Price
    FILE *fres = fopen("results.csv", "w");
    fprintf(fres, "S,CallPayoff,CallPrice,PutPayoff,PutPrice,Delta,PutDelta,Gamma,Theta\n");

    for (i = 1; i < M; i++) {
        S = i * dS;
        double call_payoff = fmax(S - K, 0.0);
        double put_payoff = fmax(K - S, 0.0);
        double put_val = V_today[i] - S + K * exp(-r * T);
        double delta = (V_today[i + 1] - V_today[i - 1]) / (2.0 * dS);
        double put_delta = delta - 1.0;
        double gamma = (V_today[i + 1] - 2.0 * V_today[i] + V_today[i - 1]) / (dS * dS);

        fprintf(fres, "%.2f,%.4f,%.4f,%.4f,%.4f,%.6f,%.6f,%.8f,%.4f\n",
                S, call_payoff, V_today[i], put_payoff, put_val,
                delta, put_delta, gamma, Theta_arr[i]);
    }
    fclose(fres);

    // 4. Exact Spot Summary
    double exact_idx = S_spot / dS;
    int idx = (int)exact_idx;
    if (idx < 1) idx = 1;
    if (idx > M - 2) idx = M - 2;
    double frac = exact_idx - idx;
    if (frac < 0.0) frac = 0.0;

    double call_price = V_today[idx] + frac * (V_today[idx + 1] - V_today[idx]);
    double delta_l = (V_today[idx + 1] - V_today[idx - 1]) / (2.0 * dS);
    double delta_r = (V_today[idx + 2] - V_today[idx]) / (2.0 * dS);
    double call_delta = delta_l + frac * (delta_r - delta_l);

    double gamma_l = (V_today[idx + 1] - 2.0 * V_today[idx] + V_today[idx - 1]) / (dS * dS);
    double gamma_r = (V_today[idx + 2] - 2.0 * V_today[idx + 1] + V_today[idx]) / (dS * dS);
    double option_gamma = gamma_l + frac * (gamma_r - gamma_l);

    double call_theta = Theta_arr[idx] + frac * (Theta_arr[idx + 1] - Theta_arr[idx]);
    double put_price = call_price - S_spot + K * exp(-r * T);
    double put_delta = call_delta - 1.0;

    FILE *fsum = fopen("summary.csv", "w");
    fprintf(fsum, "CallPrice,PutPrice,CallDelta,PutDelta,Gamma,Theta,M,N,dS\n");
    fprintf(fsum, "%.4f,%.4f,%.6f,%.6f,%.8f,%.4f,%d,%d,%.4f\n",
            call_price, put_price, call_delta, put_delta, option_gamma, call_theta, M, N, dS);
    fclose(fsum);

    printf("\nCall: %.2f | Put: %.2f | Delta: %.4f | Gamma: %.6f | Theta: %.3f\n",
           call_price, put_price, call_delta, option_gamma, call_theta);

    return 0;
}
