# GuitarPhys 物理モデル・数理仕様書

- **対象音源**: `GuitarPhys`（`net.puchinya.soraotodsl.guitar-phys`, `v1.0.1`）
- **関連文書**: [ドキュメント目次](../README.md) / [音源仕様書（ABI・パラメータ・プリセット）](audio-engine-spec.md) / [v1.0.0 完了仕様書](v1-finish-line.md) / [実装・最適化設計書](../design/dsp-architecture.md)

本書は `GuitarPhys` が満たすべき物理モデリング構造と、各音響モジュールの数理仕様（WHAT）を定義する。具体的な実装構成・最適化・ソースファイル配置（HOW）は [実装・最適化設計書](../design/dsp-architecture.md) を参照。

---

## 1. 物理モデル全体アーキテクチャ

### 1.1 エンドツーエンド音響シグナルフロー

本音源は、演奏イベントおよびストローク計画から 6 本のデュアル偏波ウェーブガイド弦を駆動し、ブリッジでの弦間共鳴・双方向 A0 / T(1,1) / B1 ボディ連成、6144-tap ステレオ Body IR 畳み込み、水平偏波ロッキング放射、専用打撃ゴルペ共振、周波数依存デュアルマイク収音、Jot 吸音付き 8ch 変調 Hadamard FDN スタジオルーム、および出力ダイナミクスを経てステレオ出力を生成する。

```mermaid
flowchart LR
    subgraph IN["1. イベント & 演奏解釈"]
        EV["Note / Expression / Strum"] --> ALLOC["6弦割り当て\n(strict_6string / poly_fallback)"]
    end

    subgraph STRINGS["2. 6弦物理ウェーブガイド"]
        ALLOC --> WG["6x 物理弦モデル\nデュアル偏波ウェーブガイド (y / x)"]
    end

    subgraph BRIDGE["3. ブリッジ連成バス (双方向)"]
        WG -->|"F[s], Fx[s], tap[s]"| SUM["Bridge Sum, X-Rock & Tilt\n(STRING_PAN: +1.0..-1.0)"]
        WG -->|"F[s]"| SYMPLP["65 Hz HPF .. 1750 Hz LPF\n(自己帰還除外バス)"]
        SUM -->|"F_sum"| RES["双方向ボディ共振器\nA0 (Q=7) + T(1,1) (Q=9) + B1 (Q=8.5)"]
        SYMPLP -->|"u_symp[s]"| WG
        RES -->|"負帰還インピーダンス負荷"| WG
    end

    subgraph BODY["4. ボディ放射・デュアルマイク・空間残響"]
        SUM -->|"F_sum, Fx, F_tilt, tap"| CONV["ボディ音響放射\n6144-tap (128ms) Stereo IR\n+ X-Rock Dipole + Golpe"]
        CONV --> MIC["デュアルマイク収音\n185Hz 近接効果 + >260Hz ITD\nM/S 幅 + A0 Peak + 2.1kHz Shelf"]
        MIC --> ROOM["3段 Schroeder ディフューザ\n+ ハイブリッド ER\n+ Jot 8ch Hadamard FDN"]
        ROOM --> DC["18 Hz DC ブロッカ"]
    end

    subgraph DYN["5. 出力ダイナミクス"]
        DC --> GAIN["マスターゲイン\n(80 Hz 平滑化 × 0.84)"]
        GAIN --> OPT["ステレオリンク True-RMS\nオプティカルレベラー (28ms, 130Hz SC-HPF)"]
        OPT --> PK["ピークリミッタ (0.60, 0.085ms)\n+ C1 ソフトシーリング (0.82..0.96)"]
        PK --> OUT["Stereo Out (L, R)"]
    end
```

### 1.2 単一弦デュアル偏波ウェーブガイド詳細構成

各弦は、表板に垂直な偏波 **$y$**（強い初期アタックと速い放射減衰）と表板に平行な偏波 **$x$**（長いサステイン）の 2 系統のデジタルウェーブガイドを並列に持ち、偏波間エネルギー保存回転・3 帯域受動損失・ハイブリッド分散 APF・非線形ブリッジ出力を統合する。

```mermaid
flowchart LR
    subgraph EXC["励振系 (Exciter)"]
        SLIP["スリップ・リリース パルス\n(84% Hermite / 16% Slip)"] --> ELPF["2極 励振 LPF"]
        NAIL["2段階 指腹 -> 爪\n(0.32..0.78ms 遅延)"] --> ELPF
        PNOISE["巻弦マイクロ・チャープ\n+ 帯域制限ピック接触音"] --> ELPF
        ELPF --> COMB["動的ピッキング位置コム\n(depth 0.38..0.94)\n+ ハーモニクス強化コム"]
    end

    COMB -->|"e_y, e_x"| ADDY["加算・片側ビビり反射 & ガード"]
    SYMPIN["u_symp\n(75% y / 25% x)"] --> ADDY

    subgraph LOOP["デュアル偏波ウェーブガイド・ループ (y / x)"]
        ADDY --> RING["デュアル遅延線\n(最大長 4096 samples)"]
        RING --> LAG["4点 3次ラグランジュ\n分数遅延 (D_y, D_x)"]
        LAG --> LPF2["2段 1次 LPF\n(厳密 ω0 位相遅延補償)"]
        LPF2 --> FRIC["対称 3タップ f² 摩擦 FIR\n(直線位相 1.0 sample)"]
        FRIC --> GAIN["広帯域放射損失ゲイン\n(g_y, g_x)"]
        GAIN --> DISP["ハイブリッド分散 APF\n(1次×2 + 基音追従2次×1)"]
        DISP --> ROT["エネルギー保存\ny/x 偏波回転 (θ ∝ 1/f0)"]
        ROT -->|"y_rot, x_rot"| ADDY
    end

    subgraph OUTBUS["ブリッジ出力・非線形付帯音"]
        ADDY -->|"y, x"| BR["線形ブリッジ力\n(0.76 y + 0.24 x) × Y_bridge"]
        ADDY -->|"y² + 0.65 x²"| PH["ファントム倍音\n(680Hz HPF -> 3.2kHz LPF)"]
        ADDY -->|"-y > clearance"| BZ["C1 フレットビビり\n(2.2..3.0kHz 2極 BP)"]
        SQ["スティック・スリップ\n2フォルマント指擦れ"] --> BSUM["ブリッジ力出力"]
        LIFT["C1 開放弦離弦パフ\n(880Hz LPF)"] --> BSUM
        XF["C1 臨界減衰\nクロスフェードテール"] --> BSUM
        BR --> BSUM
        PH --> BSUM
        BZ --> BSUM
    end
```

### 1.3 ボディ分割畳み込み・デュアルマイク・Jot 8ch FDN 構成

```mermaid
flowchart LR
    IN["drive = F_sum × g_body + tap_lpf2 × 1.15"] --> P0["Partition 0: taps 0..127\n直接時間領域 FIR\n(レイテンシ 0)"]
    IN --> STG["128-Sample フレーミング\n256点 Radix-2 FFT"]
    STG --> FDL["周波数遅延線 FDL\n(47 Partitions: taps 128..6143)"]
    FDL --> MAC["複素積和 × IR_L/R\n+ 256点 IFFT (Overlap-Save)"]

    P0 --> SUMIR["ir_l, ir_r\n(+ 96kHz低域延長 + Golpe)"]
    MAC --> SUMIR

    SUMIR --> PROX["マイク配分 & 185 Hz\nサウンドホール近接シェルフ (L)"]
    PROX --> ITD["260 Hz クロスオーバー\n高域限定 ITD (0.12..0.34 ms)"]
    ITD --> MS["M/S 幅 + 木質弦チルト\n+ X-Rock Dipole + Direct Saddle"]
    MS --> EQ["モデル別 A0 Peaking\n+ 2.1 kHz High-Shelf"]

    EQ -->|"Dry Body L/R"| MIXOUT["Room Wet Mix\n+ 18 Hz DC ブロッカ"]
    EQ -->|"HP 130Hz + LP"| DIFF["3段 Schroeder ディフューザ\n(3.1 / 5.4 / 7.9 ms)"]
    DIFF --> ER["ハイブリッド ER (前段28% + 後段72%)\n2.2 kHz LPF + 4タップ非対称"]
    DIFF --> FDN["Jot 2バンド吸音付き\n変調 8ch Hadamard FDN (全8ch出力)"]
    ER --> MIXOUT
    FDN --> MIXOUT
```

---

## 2. 記号・共通定義

| 記号 | 定義 |
| --- | --- |
| $f_s$ | サンプリング周波数（Hz, `8,000..192,000`） |
| $a(f_c)$ | 1 次ローパス極係数。$f_c \in [5.0, 0.45 f_s]$ に対し $\operatorname{clamp}(\exp(-2\pi f_c / f_s), 0, 0.9999)$ |
| $\operatorname{LPF}_{f_c}(x)[n]$ | 1 次ローパス出力 $y[n] = (1 - a(f_c)) x[n] + a(f_c) y[n-1]$ |
| $\operatorname{clamp}(x, a, b)$ | 区間制限 $\min(\max(x, a), b)$ |
| $s$ | 物理弦インデックス $0, 1, \dots, 5$（0 = 1 弦高音 E4、5 = 6 弦低音 E2） |
| $w$ | 弦プロファイルの巻弦係数（プレーン弦 `0.0`、巻弦 `0.75..1.0`） |

---

## 3. 弦物理モデルの数理仕様

### 3.1 ピッチ制御・フレットディテント・張力グライド・偏波デチューン

#### 3.1.1 スライド／グリッサンドの $C^\infty$ フレット通過ディテント

内部線形ピッチ $p[n]$（MIDI セミトーン）が目標ピッチ $p_{\text{target}}$ へ向かって移動中、フレット付きギター特有の「整数フレット近傍での滞留とフレット間での素早い移動」を次の $C^\infty$ 写像で表現する（`Slide`: $\alpha = 0.54$、所要 52 ms；`Gliss`: $\alpha = 0.36$、所要 85 ms）。

$$
p_{\text{slide}}[n] = p[n] - \frac{\alpha \cdot \operatorname{fade}[n]}{2\pi}\sin(2\pi p[n])
$$

$$
\operatorname{fade}[n] = \operatorname{clamp}\bigl(2 |p_{\text{target}} - p[n]|,\; 0,\; 1\bigr)
$$

#### 3.1.2 リップルフリー 2 乗張力ピッチグライド（$t=0$ 即時ピーク単調緩和）

発音瞬間に幾何学的な弦伸長 $(A/L)^2$ に相当する初期エネルギー $E_0$ をプリロードし、瞬時 2 乗エネルギー $E_{\text{inst}}[n]$ を 2 段カスケード 6.5 Hz 1 次 LPF で平滑化した $E_2[n]$ により、$2 f_0$ リップル由来 FM バズを排除しつつ離弦直後から単調緩和する張力グライドを算出する。

$$
E_0 = \operatorname{clamp}(0.34\, g_{\text{vel}}^2,\; 0,\; 0.85), \qquad E_{\text{inst}}[n] = \min\bigl(y^2[n] + x^2[n],\; 2.5\bigr)
$$

$$
s_L = \operatorname{clamp}(2^{\text{fret}/12},\; 1.0,\; 1.8), \qquad \Delta_{\text{glide}}[n] = \operatorname{clamp}\bigl(34.0\, E_2[n]\, p_{\text{glide}}\, \Delta_{\max}\, s_L,\; 0,\; \Delta_{\max}\bigr) \quad [\text{cent}]
$$

またパームミュート時は、ブリッジ際の境界剛性変化に伴う微小ピッチ上昇（単位: cent、42 Hz 平滑化済みパームミュート深さ $m_{\text{pm}}[n]$ に連動）を加算する。

$$
\Delta_{\text{pm}}[n] = m_{\text{pm}}[n]\,(4.2 + 3.6\, w) \quad [\text{cent}]
$$

#### 3.1.3 総合ピッチと垂直偏波 $y$・水平偏波 $x$ の基本周波数

ピッチベンド $b[n]$（約 1.4 ms 平滑化、semitone）およびビブラート変調 $v[n]$（深さ $d_{\text{vib}}$ cent、振幅包絡 $e_v[n]$）を合算して垂直偏波の基本周波数 $f_{0,y}$ と周期 $P_y$ を得る。

$$
v[n] = \sin(\phi_v[n]) \cdot \frac{d_{\text{vib}}}{100} \cdot e_v[n]
$$

$$
p_{\text{total}}[n] = \operatorname{clamp}\left(p_{\text{slide}}[n] + b[n] + v[n] + \frac{\Delta_{\text{drift}} + \Delta_{\text{glide}}[n] + \Delta_{\text{pm}}[n]}{100},\; 26,\; 112\right)
$$

$$
f_{0,y} = 440 \cdot 2^{(p_{\text{total}} - 69)/12}, \qquad P_y = \frac{f_s}{f_{0,y}}
$$

水平偏波 $x$ は垂直偏波 $y$ に対してピッチ反比例スケール $s_{\text{det}}$ を乗じた微小デチューン $\delta$ を持ち、2 次テイラー展開（誤差 $< 10^{-8}$）で計算される。

$$
s_{\text{det}} = \operatorname{clamp}\left(\frac{240}{\max(f_{0,y}, 120)},\; 0.38,\; 1.0\right), \qquad \delta = \frac{\ln 2}{1200}\,\Delta_{\text{pol}} \cdot s_{\text{det}}
$$

$$
f_{0,x} = f_{0,y}\left(1 + \delta + \frac{1}{2}\delta^2\right), \qquad P_x = P_y\left(1 - \delta + \frac{1}{2}\delta^2\right)
$$

---

### 3.2 デュアル偏波ウェーブガイド・ループ方程式

#### 3.2.1 4 点 3 次ラグランジュ分数遅延補間

実数遅延長 $D \in [3.0, 4088.0]$ を整数部 $M = \lfloor D \rfloor$ と小数部 $\mu = D - M \in [0, 1)$ に分解し、遅延線 $r[\cdot]$（長 $N = 4096$）から隣接 4 点を読み出して 3 次多項式補間を行う。

$$
y_0 = r[w - M + 1], \quad y_1 = r[w - M], \quad y_2 = r[w - M - 1], \quad y_3 = r[w - M - 2]
$$

$$
y_{\text{del}}[n] = c_0(\mu) y_0 + c_1(\mu) y_1 + c_2(\mu) y_2 + c_3(\mu) y_3
$$

$$
c_0(\mu) = -\frac{\mu(\mu-1)(\mu-2)}{6}, \qquad c_1(\mu) = \frac{(\mu+1)(\mu-1)(\mu-2)}{2}
$$

$$
c_2(\mu) = -\frac{(\mu+1)\mu(\mu-2)}{2}, \qquad c_3(\mu) = \frac{(\mu+1)\mu(\mu-1)}{6}
$$

#### 3.2.2 3 帯域受動ループ損失フィルタ

物理弦の減衰を「低域放射損失・中域空気粘性損失・高域 $f^2$ 内部摩擦」の 3 機構へ分離する。

**1) 広帯域 1 周回放射ゲイン（$T_{60}$ 変換）**

$$
g_{y/x} = \operatorname{clamp}\left(\exp\left(-\frac{\ln 1000}{\max(T_{60,y/x} f_{0,y/x},\; 0.5)}\right),\; 0.15,\; g_{\max,y/x}\right)
$$

ここで $\ln 1000 \approx 6.907755$、$g_{\max,y} = 0.9997$、$g_{\max,x} = 0.9998$ である。ステップ音切れを防ぐため、$g_{y/x}$ および高域損失係数は約 3.8 ms（42 Hz 1 次 LPF）で平滑化される。また、開放弦（ボーンナット: 高域吸収係数 `0.94`, 損失係数 `0.96`）と押弦（金属フレット＋指先肉: 高域吸収係数 `1.03..1.21`, 損失係数 `1.02 + 0.01 * fret`）の減衰差を反映する。

**2) 2 段カスケード 1 次ローパスフィルタ（基音 $\omega_0$ 厳密位相遅延補償）**

各段係数 $h_s \in [0.006, 0.44]$、基音角周波数 $\omega_0 = 2\pi f_{0,y} / f_s$ に対し次式で定義する。

$$
H_{\text{LP}}(z) = \left(\frac{1 - h_s}{1 - h_s z^{-1}}\right)^2, \qquad \tau_{\text{lp}}(\omega_0) = \frac{2}{\omega_0}\arctan\left(\frac{h_s \sin\omega_0}{1 - h_s \cos\omega_0}\right)
$$

**3) 対称 3 タップ $f^2$ 内部摩擦 FIR フィルタ**

サンプルレート比 $s_{\text{fric}} = \operatorname{clamp}((f_s / 48000)^2, 0.25, 4.0)$ を乗じた係数 $\alpha_{\text{fric}} \in [0.003, 0.15]$ により、任意のサンプルレートで物理的な $\propto f^2$ 高域ロールオフと厳密 1.0 サンプルの直線位相遅延を両立する。

$$
H_{\text{fric}}(z) = \alpha_{\text{fric}} + (1 - 2\alpha_{\text{fric}}) z^{-1} + \alpha_{\text{fric}} z^{-2}
$$

$$
\left|H_{\text{fric}}(e^{j\omega})\right| = 1 - 4\alpha_{\text{fric}}\sin^2\left(\frac{\omega}{2}\right) \approx 1 - \alpha_{\text{fric}}\omega^2, \qquad \tau_{\text{fric}} = 1.0 \quad [\text{samples}]
$$

#### 3.2.3 ハイブリッド分散オールパスフィルタとサブセント遅延補償

弦の曲げ剛性による非調和倍音ストレッチは有効弦長短縮則 $B \propto 1/L^2$ に従い、フレット番号に対してスケールされる。

$$
f_k = k f_0 \sqrt{1 + B k^2}, \qquad s_{\text{fret}} = \operatorname{clamp}(2^{\text{fret}/7.5},\; 1.0,\; 3.2)
$$

分散係数 $c$ および 2 次極半径 $r_2$ を用い、**1 次オールパス 2 段**と**基音追従極（$f_p = \operatorname{clamp}(2.6 f_{0,y}, 220, 0.22 f_s)$, $\theta_p = 2\pi f_p / f_s$）を持つ 2 次バイカッドオールパス 1 段**を直列接続する。

$$
c = -\operatorname{clamp}\bigl(1050\, B\, p_{\text{inharm}}\, s_{\text{fret}}\, s_{\text{alloy}},\; 0,\; 0.24\bigr), \qquad r_2 = \operatorname{clamp}\bigl(1.15(-c),\; 0,\; 0.30\bigr)
$$

$$
H_{\text{AP1}}(z) = \frac{c + z^{-1}}{1 + c z^{-1}}, \qquad H_{\text{AP2}}(z) = \frac{a_2 + a_1 z^{-1} + z^{-2}}{1 + a_1 z^{-1} + a_2 z^{-2}} \quad (a_1 = -2 r_2 \cos\theta_p,\; a_2 = r_2^2)
$$

基音角周波数 $\omega_0 = 2\pi f_{0,y} / f_s$ における厳密位相遅延は次の通りであり、総遅延 $D_{y/x}$ から差し引くことで全音域・高フレット（0〜15F）にわたるサブセント音程精度を保証する。

$$
\tau_{\text{ap1}}(\omega_0) = 1 - \frac{2}{\omega_0}\arctan\left(\frac{c\sin\omega_0}{1 + c\cos\omega_0}\right)
$$

$$
\tau_{\text{ap2}}(\omega_0) = 2 - \frac{2}{\omega_0}\arctan\left(\frac{a_1\sin\omega_0 + a_2\sin 2\omega_0}{1 + a_1\cos\omega_0 + a_2\cos 2\omega_0}\right)
$$

$$
\tau_{\text{disp}}(\omega_0) = 2\tau_{\text{ap1}}(\omega_0) + \tau_{\text{ap2}}(\omega_0) + 1.0
$$

$$
D_y = \operatorname{clamp}\bigl(P_y - \tau_{\text{lp},y}(\omega_0) - \tau_{\text{disp}}(\omega_0),\; 4.0,\; 4086\bigr), \qquad D_x = \operatorname{clamp}\bigl(P_x - \tau_{\text{lp},x}(\omega_0) - \tau_{\text{disp}}(\omega_0),\; 4.0,\; 4086\bigr)
$$

#### 3.2.4 ピッチ正規化エネルギー保存偏波結合とループ更新

垂直・水平偏波間の結合角 $\theta$ を基音周波数 $f_{0,y}$ に反比例させて単位時間あたりの回転速度（rad/s）を全フレットで一定に保ち、高フレット保持音での高速位相打ち消し（うねり爆発）を防止する。

$$
\theta = \operatorname{clamp}\left(\frac{72.0\, \kappa_{\text{pol}}\, (0.30 + 1.15\, p_{\text{pol}})}{\max(f_{0,y},\; 60.0)},\; 0,\; 0.008\right)
$$

$$
\begin{pmatrix}
y_{\text{rot}}[n] \\
x_{\text{rot}}[n]
\end{pmatrix}
=
\begin{pmatrix}
1 - \frac{1}{2}\theta^2 & \theta \\
-\theta & 1 - \frac{1}{2}\theta^2
\end{pmatrix}
\begin{pmatrix}
y_{\text{filt}}[n] \\
x_{\text{filt}}[n]
\end{pmatrix}
$$

遅延線へ書き込む次サンプルは、通常振幅（$|z| \le 2.5$）では完全線形とし、異常大入力時のみ $C^1$ 連続ガードで数値発散を防ぐ。フレットビビり超過時は垂直偏波側へ片側ソフト反射 $r_{\text{fret}}[n]$ を加算する。

$$
\operatorname{guard}(z) =
\begin{cases}
z, & |z| \le 2.5 \\
\operatorname{sgn}(z)\bigl(2.5 + \tanh(|z| - 2.5)\bigr), & |z| > 2.5
\end{cases}
$$

$$
y_{\text{next}}[n] = \operatorname{guard}\bigl(y_{\text{rot}}[n] + e_y[n] + 0.75\, u_{\text{symp}}[n] + r_{\text{fret}}[n]\bigr)
$$

$$
x_{\text{next}}[n] = \operatorname{guard}\bigl(x_{\text{rot}}[n] + e_x[n] + 0.25\, u_{\text{symp}}[n]\bigr)
$$

---

### 3.3 励振モデル・ピッキング位置コム・ゼロクリック遷移

#### 3.3.1 スリップ・リリース非対称速度パルス ＆ 巻弦マイクロ・チャープ

正規化位相 $\phi \in [0, 1]$、スリップ切替比 $\rho \in [0.68, 0.865]$（デフォルト `0.84`）に対し、前半はエルミート 3 次曲線で張力を蓄積し、後半で 2 次曲線により急速に離弦する（面積正規化 $A_{\text{norm}} = \operatorname{clamp}(0.0012 f_s / N_{\text{exc}}, 0.72, 1.32)$ 付き）。

$$
s(\phi) =
\begin{cases}
\left(\dfrac{\phi}{\rho}\right)^2 \left(3 - 2\dfrac{\phi}{\rho}\right), & 0 \le \phi < \rho \\[10pt]
\left(\dfrac{1-\phi}{1-\rho}\right)^2, & \rho \le \phi \le 1
\end{cases}
$$

このパルスは 2 極励振 LPF（第 1 極 $a_1 = a(f_{\text{lpf}})$、第 2 極 $a_2 = 0.42 a_1$）で整形される。アップストロークでは初期変位極性を反転（$e_y \to -e_y$、$e_x \to -0.75 e_x$）し、接触幅を `0.89x`、LPF を `1.06x` としてダウン／アップの物理的非対称性を再現する。  
さらに巻弦ピック接触時には、ピック先端がブロンズ巻線の山を横切る準周期マイクロ・チャープ（2.35–4.1 kHz 帯、緩やかな上昇スイープ付き）を帯域制限ノイズと合成して重畳する。

#### 3.3.2 2 段階「指腹 → 爪」離弦モデル

指弾き（`finger_mix > 0.15` / `Finger` / `Thumb`）では、指腹パルス開始から 0.32–0.78 ms 遅延させて第 2 ステージの爪エッジ離弦パルス（Hann 2 乗窓付き帯域制限波形）を重畳する。

$$
e_{\text{nail}}(u) = \operatorname{LPF}_{\text{nail}}\Bigl(g_{\text{nail}}\,\sin^2(\pi u)\,\bigl(\sin(\psi u) + 0.28\sin(1.55\,\psi u)\bigr)\Bigr), \qquad u \in [0, 1]
$$

#### 3.3.3 動的ピッキング位置コムフィルタ ＆ ハーモニクス強化コム

弦長比 $\beta \in [0.05, 0.50]$ におけるピッキング反射を遅延線長 $\beta D_y$ のフィードフォワードコムで表現する。接触幅の狭いハードピックでは $\alpha_{\text{comb}} \approx 0.93$、広い指腹では $\approx 0.68$、ハーモニクスでは `0.58`、Pull-off では `0.50`（水平偏波優位・広指腹コム）へ動的制御する。

$$
e_{\text{comb}}[n] = e[n] - \alpha_{\text{comb}}\, e[n - \beta D_y]
$$

$$
\left|H_{\text{comb}}(\omega)\right| = \sqrt{1 + \alpha_{\text{comb}}^2 - 2\alpha_{\text{comb}}\cos(\omega\beta D_y)}
$$

ハーモニクス奏法時はさらに倍音基音周期 $D_h = f_s / f_{\text{harm}}$ の減衰型強化コム（初期 $m_h[0] = 0.36$）を付加する。

$$
e_{\text{final}}[n] = 0.78\bigl(e_{\text{comb}}[n] + m_h[n]\, e[n - D_h]\bigr)
$$

#### 3.3.4 2 フェーズ再ピッキング ＆ $C^1$ 連続臨界減衰クロスフェードテール

同一フレット再ピッキング時は、**フェーズ 1（接触ダンプ区間: 0.7–2.8 ms）**でループ全体を `0.68x` へ滑らかに減衰しつつピック先端による漸進的高域吸収＋接触ブラッシュを適用し、続く **フェーズ 2** で新たな離弦パルスを注入する。  
フレット変更・ハンマリング・プリング・ハードミュート等で波形が途切れる際は、直前値 $y_0$ と直前傾き $v_0 = y[-1] - y[-2]$ を一致させた臨界減衰 2 次系（減衰率 $r = \exp(-1 / (0.00103 f_s))$）で滑らかに減衰させる。

$$
y_{\text{tail}}[n] = r\bigl(y_{\text{tail}}[n-1] + v_{\text{tail}}[n-1]\bigr), \qquad v_{\text{tail}}[n] = r\, v_{\text{tail}}[n-1]
$$

初期条件 $y_{\text{tail}} \leftarrow y_{\text{tail}} + \gamma y_0$、$v_{\text{tail}} \leftarrow v_{\text{tail}} + \gamma v_0 + (1 - r)\gamma y_0$ により、$n=0$ で値・1 階微分ともに連続（$C^1$）となりクリックノイズを完全に排除する。

---

### 3.4 モード選択的ボディ連成・ファントム倍音・非線形付帯音

#### 3.4.1 モード選択的弦–ボディアドミタンス連成（A0 / T(1,1) / B1）

弦の基音 $f_{0,y}$ または第 2 倍音 $2 f_{0,y}$ がボディ低次モード $f_m$（$m=0,1,2$ がそれぞれ A0, T(1,1), B1；`body_size` と `body_wood` でスケール済）に近接すると、ローレンツ型結合係数 $\kappa_{\text{body}}$（$Q \approx 8$, 帯域 $B_m = 0.125 f_m$, 重み $w_0 = 0.14, w_1 = 0.16, w_2 = 0.09$）が増加し、$T_{60,y} \propto (1 + \kappa_{\text{body}})^{-1}$ の減衰促進とブリッジ放射増大を生じる。

$$
\kappa_{\text{body}} = \operatorname{clamp}\left(\sum_{m=0}^{2} w_m \left[\frac{1}{1 + \left(\dfrac{f_{0,y} - f_m}{B_m}\right)^2} + \frac{0.35}{1 + \left(\dfrac{2 f_{0,y} - f_m}{B_m}\right)^2}\right],\; 0,\; 0.22\right)
$$

#### 3.4.2 ブリッジ出力と帯域制限ファントム倍音（縦振動・張力変調）

横振動による張力変調（2 乗項 $q[n] = \min(y^2[n] + 0.65 x^2[n], 1.6)$）を 680 Hz HPF → 3.2 kHz LPF の 2 極帯域制限フィルタへ通し、DC・低域濁り・エイリアシングを防ぎつつ強奏時の倍音和差（ファントム倍音）をブリッジ力へ注入する。

$$
F_{\text{raw}}[n] = \Bigl(\bigl(0.76\, y[n] + 0.24\, x[n]\bigr)\, Y_{\text{bridge}}(1 + 0.35\,\kappa_{\text{body}}) + g_{\text{phantom}}\,\operatorname{BPF}_{680\text{-}3200}\bigl(q[n]\bigr)\Bigr)\cdot m_{\text{mute}}[n]
$$

ここでハードミュート時の $m_{\text{mute}}[n]$ は $C^1$ 連続な Raised Cosine 窓 $\frac{1}{2}(1 + \cos(\pi u))$ である。最終的な弦ブリッジ出力および水平偏波ブリッジ力は次式で与えられる。

$$
F_s[n] = F_{\text{raw}}[n] + y_{\text{tail}}[n] + y_{\text{squeak}}[n] + y_{\text{buzz}}[n] + y_{\text{air}}[n] + y_{\text{lift}}[n]
$$

$$
F_{x,s}[n] = x[n]\, Y_{\text{bridge}}\, m_{\text{mute}}[n]
$$

#### 3.4.3 フレットビビり・スイープ 2 フォルマント指擦れ・開放弦離弦パフ

- **フレットビビり（ウェーブガイド内 $C^1$ 片側ソフト反射＋$f_0$ 同期共振器）**：垂直変位 $-y[n]$ がクリアランス $d_{\text{clear}} = \operatorname{clamp}(1.36 - 0.92 p_{\text{buzz}} - 0.06 w, 0.36, 1.38)$ を超過したときのみ、超過量 $\Delta_y = -y[n] - d_{\text{clear}} > 0$ に対してループ内片側反射 $r_{\text{fret}}[n] = \min(0.32\,\Delta_y^2\, p_{\text{buzz}}, 0.12)$ を戻しつつ、弦別中心周波数 $f_{\text{bz}} = 2200 + 160(5 - s)$ Hz（$Q = 3.8$）の 2 極共振器を駆動する。
- **スイープ 2 フォルマント指擦れ（スティック・スリップ変調付き）**：巻弦のスライド／大移動／離弦時に $f_1 \approx 0.70 f_{\text{sq}}$（$Q_1 \approx 0.48 Q_{\text{sq}}$）と $f_2 \approx 1.14 f_{\text{sq}}$（$Q_2 \approx 0.54 Q_{\text{sq}}$）の並列 2 極共振器を 165 Hz 帯スティック・スリップ変調（$0.72 + 0.28\sin\phi_{\text{ss}}$）付きで駆動する。
- **コードチェンジ離弦パフ**：押弦ノート解放時に **開放弦ピッチ（カポ込み）** の基音＋第 2 倍音を帯びた 14 ms の $\sin^2(\pi u)$ 窓付き信号（880 Hz LPF 経由）を微弱出力する。

---

## 4. ブリッジ連成・ボディ共鳴・空間処理の数理仕様

### 4.1 弦間ブリッジ共鳴 ＆ 双方向 A0 / T(1,1) / B1 ボディ連成

各弦 $s$ の出力 $F_s[n]$ を帯域制限（65 Hz HPF .. 1750 Hz LPF）した総和から **自弦成分を除外** することで自己発振を物理的に遮断しつつ高次倍音の開放弦ハローを実現する。同時に総ブリッジ力 $F_{\text{sum}}[n-1] = \sum_{j=0}^{5} F_j[n-1]$ で 3 本のユニティピーク 2 極バンドパス共振器（Helmholtz A0: $Q_0=7$、トップ板 T(1,1): $Q_1=9$、裏板 B1: $Q_2=8.5$；周波数は Body IR および `body_size` ワープ率 $1 + 0.16(0.56 - s_{\text{body}})$ と完全統一）を駆動し、**パッシブ符号（負帰還インピーダンス負荷）** で各弦へ帰還する。

$$
H_m(z) = \frac{\dfrac{1 - r_m^2}{2}(1 - z^{-2})}{1 - 2 r_m \cos(\omega_m) z^{-1} + r_m^2 z^{-2}}, \qquad r_m = \exp\left(-\frac{\pi f_m}{Q_m f_s}\right), \qquad m \in \{0, 1, 2\}
$$

$$
u_{\text{symp},s}[n] = g_{\text{symp}} \sum_{j \neq s} \tilde{F}_j[n-1] - Y_{\text{bridge},s} \cdot \operatorname{clamp}\Bigl(g_{\text{fb}}\bigl(0.48\, y_{A0}[n] + 0.36\, y_{T1}[n] + 0.16\, y_{B1}[n]\bigr),\; -0.045,\; 0.045\Bigr)
$$

また、ブリッジサドル上の物理的な弦配置（1 弦高音側 `+1.0` 〜 6 弦低音側 `-1.0`、`pan = [+1.0, +0.6, +0.2, -0.2, -0.6, -1.0]`）に基づく空間チルト成分および水平偏波ブリッジ総和をボディ部へ同時に供給する。

$$
F_{\text{tilt}}[n] = \sum_{s=0}^{5} \operatorname{pan}_s \cdot F_s[n], \qquad F_{x,\text{sum}}[n] = \sum_{s=0}^{5} F_{x,s}[n]
$$

---

### 4.2 因果最小位相 6144-tap (128.0 ms) ステレオ Body IR 物理合成

4 モデル × 2 トーンウッド（`rosewood` / `mahogany`）の計 **8 本** の 48 kHz ステレオ IR を以下の手順でオフライン物理合成する。

#### 4.2.1 モーダル重畳（低次結合モード 8〜9 個 ＋ 高密度プレートモード約 390 個, 770–11400 Hz）

各モード $k$（周波数 $f_k$, 品質係数 $Q_k$, 目標振幅 $A_k$, 左右マイク結合係数 $w_{L/R,k}$, 直交異方性木目分散到達時間 $n_{0,k}$）の減衰正弦波をスペクトルピーク正規化係数 $2\sigma_k$（$\sigma_k = \pi f_k / (Q_k f_s)$）付きで重畳し、さらに初期 1.15 / 2.35 / 3.70 ms の早期ブリッジプレート木質過渡を加算する。

$$
h_{L/R}^{\text{raw}}[n] = h_{\text{direct},L/R}[n] + \sum_{k} 2\sigma_k A_k w_{L/R,k}\, e^{-\sigma_k (n - n_{0,k})} \sin\bigl(\omega_k (n - n_{0,k}) + \phi_{L/R,k}\bigr)\, u[n - n_{0,k}]
$$

#### 4.2.2 テール高域吸音ブレンド

開始時刻 $t_{\text{start}}$（`rosewood`: 5.2 ms / 1420 Hz LPF、`mahogany`: 3.6 ms / 1120 Hz LPF）以降を滑らかに 1 次 LPF 出力へブレンドし、高域の粒状テイルを除去する。

#### 4.2.3 8192 点ゼロパディング実ケプストラム（Real Cepstrum）因果最小位相補正

目標伝達関数 $G_{\text{target}}(\omega)$ と 0.95 オクターブ平滑スペクトル $\bar{M}(\omega)$ の補正比 $C(\omega) = \operatorname{clamp}(G_{\text{target}}(\omega)/\bar{M}(\omega), 0.18, 3.8)$ に対し、実ケプストラムに因果リフタ $\mathcal{L}_{\text{causal}}$（$n=0, N/2$ は 1 倍、$1 \le n < N/2$ は 2 倍、$n > N/2$ は 0）を適用して最小位相フィルタ $H_{\min}(e^{j\omega})$ を生成・乗算する。これによりゼロ位相プリリンギングを完全に排除し、$t=0$ のアタック立ち上がりを鋭く保つ。

$$
H_{\min}(e^{j\omega}) = \exp\Bigl(\mathcal{F}\bigl\{\mathcal{L}_{\text{causal}}\,\mathcal{F}^{-1}\{\ln C(\omega)\}\bigr\}\Bigr)
$$

#### 4.2.4 DC 除去・Raised Cosine 末尾フェード（512 samples）＆ 1/3 オクターブエネルギー正規化

100–5500 Hz の 12 帯域平均 RMS 振幅を `1.55` に正規化し、16-bit ピーク正規化テーブルとして内蔵する。

#### トーンウッド（`body_wood`）と弦素材（`string_material`）の物理差分

| パラメータ | 識別子 | 物理パラメータ・IR への作用（基準比） |
| --- | --- | --- |
| `body_wood` | `rosewood` | Rosewood 専用 6144-tap IR ロード。深い A0・僅かなミッドスクープ・高 Q による長い高域倍音カーテン。 |
| `body_wood` | `mahogany` | Mahogany 専用 6144-tap IR ロード：A0 +3.2% / T(1,1) +2.0% / B1 +5.5%、低域 Q `0.78x`、中域（中心 640 Hz）+2.3 dB・低次ダイポール振幅 `1.24x`、1.8 kHz 以上の高域内部減衰強化（低 Q 指数 0.68＋1120 Hz / 3.6 ms テール吸音）、直接過渡 `1.12x`。弦間共鳴 `0.84x`・双方向 A0/T(1,1)/B1 帰還 `0.88x` へタイト化。 |
| `string_material` | `phosphor_bronze` | 基準特性（92/8 銅錫＋リン）。温かく中域が豊かなバランスと滑らかな高次倍音。 |
| `string_material` | `bronze_80_20` | 巻弦係数 $w \in [0, 1]$ で重み付け（80/20 真鍮巻線）：励振パルス幅 $(1 - 0.08w)$、励振 LPF $(1.04 + 0.18w)$、ピックノイズ $(1 + 0.22w)$、爪エッジ $(1.03 + 0.12w)$、高域ループ損失 $h_y(1 - 0.16w)$・$h_x(1 - 0.14w)$、$T_{60}$ 僅少短縮 $(1 - 0.06w)$、内部摩擦 $(1 + 0.08w)$、分散剛性 $(1 + 0.10w)$、ファントム倍音 $(1 + 0.18w)$、指擦れフォルマント +7%。 |

---

### 4.3 ゼロレイテンシ分割畳み込み・デュアルマイク・Jot 8ch Hadamard FDN

#### 4.3.1 ゼロレイテンシ分割畳み込み・専用ゴルペ・高サンプルレート延長

ボディ駆動信号 $x[n] = g_{\text{body}} F_{\text{sum}}[n] + 1.15\,\operatorname{LPF}_{390}^2(T_{\text{tap}}[n])$ を Partition 0（直接時間領域 FIR, $L=128$）と Partitions 1..47（256 点 Radix-2 Overlap-Save FFT 周波数遅延線）でゼロレイテンシ畳み込みする。

$$
y_{\text{IR},L/R}[n] = \underbrace{\sum_{k=0}^{127} h_{L/R}[k]\, x[n-k]}_{\text{Partition 0 (Direct FIR, Latency = 0)}} + \underbrace{\sum_{p=1}^{47} \mathcal{F}_{256}^{-1}\bigl\{X_{m-p} \odot H_{p,L/R}\bigr\}\bigl[128 + (n \bmod 128)\bigr]}_{\text{Partitions 1..47 (Overlap-Save FDL)}}
$$

さらに打撃信号 $\operatorname{LPF}_{390}^2(T_{\text{tap}}[n])$ は、モデル別 A0 空気室共振（$Q=5.2$）＋表板打撃共振（$1.18 f_{T1}$, $Q=4.0$）からなる専用サウンドボード・ゴルペパスへ並列入力され、ステレオ IR 出力へ加算される。また $f_s > 52\text{ kHz}$ 動作時は 6144-tap 短縮分を補う A0 / T(1,1) 低域モーダルテイル延長器が作動する（44.1 / 48 kHz 時はゲイン 0）。

$f_s \neq 48\text{ kHz}$ または `body_size` $s_{\text{body}} \neq 0.56$ の場合、時間軸ワープ比 $\rho_{\text{warp}}$ およびダウンサンプリング時のアンチエイリアシング遮断 $f_c = \min(1.0, 0.96/\rho_{\text{warp}})$ を用いて **8 タップ Hann 窓付き帯域制限 sinc 補間**（半径 $R = 4$）で IR を再リサンプリング・再パーティション化する。

$$
\rho_{\text{warp}} = \frac{48000}{f_s}\bigl(1 + 0.16(0.56 - s_{\text{body}})\bigr)
$$

#### 4.3.2 周波数依存デュアルマイク・偏波ロッキング放射・M/S・ボディ EQ

サウンドホール側（L: 重み $1.15 - 0.35 m_b$）へ 185 Hz 近接効果ローシェルフを適用し、260 Hz クロスオーバーで低域（モノ位相完全整合）と高域を分離して、高域のみに `stereo_width` 連動の微小 ITD（スパン $0.12 + 0.22 w_{\text{st}}$ ms）を付与する。

$$
m_L^{\text{prox}} = m_L + 0.22(1 - m_b)\,\operatorname{LPF}_{185}(m_L)
$$

続いて M/S 幅調整（$M = \frac{1}{2}(m_L + m_R)$, $S = \frac{1}{2}(m_L - m_R)(0.20 + 1.25 w_{\text{st}})$）、木質帯域整形（240 Hz–3.4 kHz）済の弦別チルト $\tilde{F}_{\text{tilt}}$、水平偏波 $F_{x,\text{sum}}$ 駆動のブリッジ・ロッキング T(2,1) クロスダイポール共振 $y_{\text{rock}}$（$Q=4.2$）、ダイレクトサドル成分混合、モデル別 A0 ピーキング・バイカッド（$Q=3.2$, ±4.2 dB）、および 2.1 kHz 1 次ハイシェルフを通過する。

$$
b_L = M + S - 0.085 w_{\text{st}} \tilde{F}_{\text{tilt}} + 0.065 w_{\text{st}} y_{\text{rock}}, \qquad b_R = M - S + 0.085 w_{\text{st}} \tilde{F}_{\text{tilt}} - 0.053 w_{\text{st}} y_{\text{rock}}
$$

#### 4.3.3 3 段 Schroeder ディフューザ ＋ ハイブリッド ER ＋ Jot 吸収付き 8ch Hadamard FDN

130 Hz HPF と吸音 LPF を通過した信号を 3 段オールパスディフューザ（3.11 / 5.37 / 7.89 ms × $s_{\text{delay}}$、フィードバック係数 $g = 0.56, 0.52, 0.48$）へ入力する。

$$
H_{\text{diff},i}(z) = \frac{g_i + z^{-L_i}}{1 + g_i z^{-L_i}}
$$

ディフューザ前段（28%）と後段（72%）を混合したハイブリッド信号から 2.2 kHz LPF 経由の 4 タップ非対称ブース ER（L: 6.81, 11.29, 15.73, 21.41 ms、R: 7.93, 12.61, 17.23, 22.97 ms）を取り出すとともに、8 本の素数長遅延線（15.53–44.21 ms × $s_{\text{delay}}$、0.19–0.53 Hz の 8 相正弦波遅延変調 ±4 サンプル付き）と **Jot 方式の遅延線長比例 2 バンド吸音フィルタ**、直交 $8\times 8$ Walsh-Hadamard 行列 $\mathbf{M} = \frac{1}{\sqrt{8}}\mathbf{H}_8$ による FDN、および全 8ch 直交ステレオ出力タップで残響を生成する。

$$
s_{\text{delay}} = 0.70 + 0.62\, r_{\text{sz}}, \qquad T_{60,\text{room}} = 0.19 + 0.24\, r_{\text{sz}} + 0.52\, r_{\text{sz}}^2 \quad [\text{s}]
$$

$$
T_{60,\text{high}} = (0.28 + 0.14\, r_{\text{sz}})\, T_{60,\text{room}}
$$

$$
g_k = \operatorname{clamp}\left(\exp\left(-\frac{6.907755\, d_k}{T_{60,\text{room}} f_s}\right),\; 0.15,\; 0.90\right), \qquad b_k = \frac{1 - g_{\text{nyq},k}/g_k}{1 + g_{\text{nyq},k}/g_k}
$$

$$
\mathbf{m}[n] = \frac{1}{\sqrt{8}}\mathbf{H}_8 \bigl(\mathbf{g} \odot \mathbf{y}_{\text{lp}}[n]\bigr)
$$

$$
r_L[n] = \frac{1}{2}\bigl(m_1[n] + m_2[n] + m_5[n] - m_6[n]\bigr), \qquad r_R[n] = \frac{1}{2}\bigl(m_1[n] - m_2[n] - m_5[n] - m_6[n]\bigr)
$$

最終的に 18 Hz 1 次 DC ブロッカ（$r_{\text{dc}} = \exp(-2\pi \cdot 18 / f_s)$）を通過する。

$$
H_{\text{DC}}(z) = \frac{1 - z^{-1}}{1 - r_{\text{dc}} z^{-1}}
$$

---

## 5. 出力ダイナミクス ＆ ストローク物理モデル

### 5.1 出力ダイナミクス

#### 5.1.1 ステレオリンク True-RMS オプティカルレベラー（130 Hz サイドチェイン HPF 付き）

ドライブ $d_{L/R}[n] = 0.84\, g_{\text{master}}[n]\, y_{L/R}[n]$ に対し、130 Hz サイドチェイン HPF 通過成分（68% HPF + 32% フルバンド）から両チャネル最大瞬時電力 $p[n] = \max(s_L^2[n], s_R^2[n])$ を 28 ms 時定数で積分した $E_{\text{rms}}[n]$ により、低音 E2 / A0 胴鳴りによる高音弦ポンピングを防止しつつ閾値 $\theta_{\text{rms}} = 0.095$（-20.4 dBFS）超過時のみパワー領域で滑らかにゲインを低減する（18 ms アタック / 220 ms リリース、メイクアップ `1.15x`）。

$$
s_{L/R}[n] = d_{L/R}[n] - 0.68\,\operatorname{LPF}_{130}(d_{L/R})[n]
$$

$$
G_{\text{target}}[n] =
\begin{cases}
1, & E_{\text{rms}}[n] \le \theta_{\text{rms}}^2 \\[10pt]
\operatorname{clamp}\left(\dfrac{1}{1 + 0.32\left(E_{\text{rms}}[n]/\theta_{\text{rms}}^2 - 1\right)},\; 0.45,\; 1.0\right), & E_{\text{rms}}[n] > \theta_{\text{rms}}^2
\end{cases}
$$

#### 5.1.2 透明ピークリミッタ ＆ $C^1$ 連続緊急ソフトシーリング

メイクアップ後信号の瞬時ピーク $\max(|m_L|, |m_R|)$ を瞬時捕捉・180 ms リリースで追跡し、閾値 $\theta_{\text{pk}} = 0.60$ 超過時に $G_{\text{pk}} = \operatorname{clamp}(\theta_{\text{pk}} / P_{\text{env}}, 0.35, 1.0)$ を 0.085 ms アタック / 180 ms リリースで適用する。最終段に $T = 0.82$, $C = 0.96$ の $C^1$ 連続ソフトシーリングを配置し、通常・強奏域では完全線形を維持しつつ緊急クリップを防ぐ。

$$
y_{\text{out}}(x) =
\begin{cases}
x, & |x| \le T \\[10pt]
\operatorname{sgn}(x)\left(T + (C - T)\tanh\left(\dfrac{|x| - T}{C - T}\right)\right), & |x| > T
\end{cases}
$$

---

### 5.2 ヒューマン・ストローク物理モデル

コードストローク（$K$ 本発音）の総掃引時間 $T_{\text{sweep}}$ と各弦発音タイミング $\Delta t_k$（$u_k = k / \max(K-1, 1) \in [0, 1]$）は次の物理経験則で決定論的に計算される。

$$
T_{\text{base}} = 58.0 \cdot 2^{-2.15\, s_{\text{speed}}} \quad [\text{ms}]
$$

$$
M_{\text{tempo}} = 1 + \Bigl(\operatorname{clamp}\bigl(2^{0.82(100 - \text{BPM})/72},\; 0.52,\; 1.85\bigr) - 1\Bigr)\, s_{\text{sync}}, \qquad M_{\text{vel}} = 1 + (0.68 - v_{\text{eff}})\, 0.72\, s_{\text{vel}}
$$

$$
T_{\text{sweep}} = \operatorname{clamp}\left(T_{\text{base}}\, M_{\text{tempo}}\, M_{\text{vel}}\, M_{\text{style}}\, M_{\text{dir}}\, \frac{K - 1}{5}\, M_{\text{human}},\; 0,\; 260\right) \times 10^{-3} \quad [\text{s}]
$$

$$
t_{\text{norm}}(u) = \operatorname{clamp}\bigl(u + 0.34\,\kappa_{\text{curve}}\, u(1 - u),\; 0,\; 1\bigr), \qquad \Delta t_k = \Delta t_{\text{groove}} + t_{\text{norm}}(u_k)\, T_{\text{sweep}} + \Delta t_{\text{str},k}
$$

ここでアップストロークでは $M_{\text{dir}} = 0.84$ かつ高音側 `strum_up_strings` 本を優先対象とする。またコードチェンジ直前の左手離弦ギャップは次式で与えられる（バレーコード判定時は $M_{\text{barre}} = 1.30$、それ以外は `1.0`）。

$$
T_{\text{lift}} = \operatorname{clamp}\left((0.010 + 0.024\, g_{\text{gap}})\,\operatorname{clamp}\left(\frac{110}{\text{BPM}},\; 0.55,\; 1.55\right) M_{\text{barre}},\; 0.008,\; 0.048\right) \quad [\text{s}]
$$
