# GuitarPhys 音源仕様書

- **プラグイン ID**: `net.puchinya.soraotodsl.guitar-phys`
- **プラグイン名**: `GuitarPhys`
- **バージョン**: `0.1.4`
- **準拠 ABI**: soraotoDSL Plugin ABI 1.0 (`soraoto.plugin.v1`, `0x00010000`)
- **正本定義**: [descriptor.json](../../metadata/descriptor.json), [interface.soraoto](../../metadata/interface.soraoto), [presets.json](../../metadata/presets.json)
- **関連文書**: [ドキュメント目次](../README.md) / [実装・最適化設計書](../design/dsp-architecture.md)

---

## 1. 概要・非機能仕様

`GuitarPhys` は、`#![no_std]` Rust で実装された 6 弦物理モデリング・アコースティックギター音源である。Core Wasm (`wasm32-unknown-unknown` + `simd128`) プラグインとして `soraoto_dsl` / `vscode-guitar-dsl` で動作するほか、ABI 非依存のネイティブ Rust ライブラリ（`guitar-phys-core`）として CLI レンダラや将来的な `SuperSynth` 統合にも対応する。

| 項目 | 仕様 |
| --- | --- |
| オーディオ出力 | ステレオ 2ch（Main Out: L / R, `f32`） |
| イベント入力 | 16ch ノートイベントバス（`soraoto-note-v1`） |
| ホストインポート | **0**（完全スタンドアロン Core Wasm） |
| 必須 WASM 拡張 | `simd128` |
| 処理レイテンシ | **0 サンプル**（Partition 0 時間領域 FIR + 256 点 Overlap-Save 分割畳み込み） |
| 推奨テイル長 | $4.5 \times f_s$ サンプル |
| 対応サンプルレート | `8,000 Hz 〜 192,000 Hz`（主要検証: `44.1 / 48 / 96 kHz`） |
| 最大フレーム長（ABI） | `8,192` フレーム / ブロック |
| 決定性・不変性 | **完全ビット決定性**（`deterministic_dsp: true`）、**ブロックサイズ不変**（任意ブロック分割でビット一致） |
| 最大同時インスタンス | `64`（Descriptor 宣言値） |
| パラメータ / プリセット | 全 **37** パラメータ / 全 **4** 物理モデル / 全 **10** ファクトリプリセット |
| Body IR 構成 | 全 **8** 本の因果最小位相 6144-tap（128.0 ms @ 48 kHz）ステレオ IR（4 モデル × Rosewood / Mahogany） |
| 埋め込みカスタムセクション | `soraoto.plugin.v1`（CBOR Descriptor）, `soraoto.interface`（DSL テキスト） |

---

## 2. 物理モデル全体アーキテクチャ

### 2.1 エンドツーエンド DSP シグナルフロー

`GuitarEngine` は、演奏イベント・ストローク計画から 6 本のデュアル偏波ウェーブガイド弦を駆動し、ブリッジでの弦間共鳴・双方向 A0 / T(1,1) ボディ連成、6144-tap ステレオ Body IR 畳み込み、周波数依存デュアルマイク収音、8ch 変調 Hadamard FDN スタジオルーム、および出力ダイナミクスを経てステレオ出力を生成する。

```mermaid
flowchart LR
    subgraph IN["1. イベント & 演奏解釈"]
        EV["GuitarEvent / StrumPlan"] --> ALLOC["StringAllocator\n(strict_6string / poly_fallback)"]
    end

    subgraph STRINGS["2. 6弦物理ウェーブガイド"]
        ALLOC --> WG["6x PhysicalString\nDual-Polarization Waveguide (y / x)"]
    end

    subgraph BRIDGE["3. ブリッジ連成バス (双方向)"]
        WG -->|"bf[s], tap[s]"| SUM["Bridge Sum & Tilt\n(STRING_PAN: +1.0..-1.0)"]
        WG -->|"bf[s]"| SYMPLP["950 Hz 1-Pole LPF\n(自己帰還除外バス)"]
        SUM -->|"raw_bridge"| RES["Bidirectional Body Resonators\nHelmholtz A0 (Q=7) + Top T(1,1) (Q=9)"]
        SYMPLP -->|"symp_drive[s]"| WG
        RES -->|"負帰還インピーダンス負荷"| WG
    end

    subgraph BODY["4. ボディ放射・デュアルマイク・空間残響"]
        SUM -->|"bridge_sum, bridge_tilt, tap_sum"| CONV["BodyConvolver\n6144-tap (128ms) Stereo IR\n(Rosewood / Mahogany × 4 Models)"]
        CONV --> MIC["Dual-Mic Model\n185Hz 近接効果 + >260Hz ITD\nM/S 幅 + A0 Peak + 2.1kHz Shelf"]
        MIC --> ROOM["3-Stage Schroeder Diffuser\n+ 4-Tap Booth ER\n+ Modulated 8ch Hadamard FDN"]
        ROOM --> DC["18 Hz DC Blocker"]
    end

    subgraph DYN["5. 出力ダイナミクス"]
        DC --> GAIN["Master Gain\n(80 Hz 平滑化 × 0.84)"]
        GAIN --> OPT["Stereo-Linked True-RMS\nOptical Leveler (28ms RMS)"]
        OPT --> PK["Peak Limiter (0.63)\n+ C1 Soft Ceiling (0.82..0.96)"]
        PK --> OUT["Stereo Out (L, R)"]
    end
```

### 2.2 単一弦デュアル偏波ウェーブガイド詳細アーキテクチャ

各弦（`PhysicalString`）は、表板に垂直な偏波 **$y$**（強い初期アタックと速い放射減衰）と表板に平行な偏波 **$x$**（長いサステイン）の 2 系統のデジタルウェーブガイドを並列に持ち、偏波間エネルギー保存回転・3 帯域受動損失・ハイブリッド分散 APF・非線形ブリッジ出力を統合している。

```mermaid
flowchart LR
    subgraph EXC["励振系 (Exciter)"]
        SLIP["Slip-Release Pulse\n(84% Hermite / 16% Slip)"] --> ELPF["2-Pole Exciter LPF"]
        NAIL["2-Stage Finger -> Nail\n(0.32..0.78ms Delay)"] --> ELPF
        PNOISE["Band-Limited Pick/Brush Noise\n(2.1kHz LPF)"] --> ELPF
        ELPF --> COMB["Dynamic Pick-Pos Comb\n(depth 0.58..0.94)\n+ Harmonic Reinforce Comb"]
    end

    COMB -->|"exc_y, exc_x"| ADDY["加算 & wg_guard"]
    SYMPIN["symp_drive\n(75% y / 25% x)"] --> ADDY

    subgraph LOOP["デュアル偏波ウェーブガイド・ループ (y / x)"]
        ADDY --> RING["Dual Ring Buffers\n(WG_BUF_LEN = 4096 + 4 mirror)"]
        RING --> LAG["4-pt 3rd-Order Lagrange\nFractional Delay (D_y, D_x)"]
        LAG --> LPF2["2-Stage 1-Pole LPF\n(中域サステイン保持)"]
        LPF2 --> FRIC["3-Tap Symmetric f² Friction FIR\n(直線位相 1.0 sample)"]
        FRIC --> GAIN["Broadband Loss Gain\n(g_smooth_y, g_smooth_x)"]
        GAIN --> DISP["Hybrid Dispersion APF\n(2x 1st-Order + 1x 2nd-Order)"]
        DISP --> ROT["Energy-Conserving\ny/x Rotation (θ ∝ 1/f0)"]
        ROT -->|"post_y, rot_x"| ADDY
    end

    subgraph OUTBUS["ブリッジ出力・非線形付帯音"]
        ADDY -->|"next_y, next_x"| BR["Linear Bridge Force\n(0.76 y + 0.24 x) × Y_bridge"]
        ADDY -->|"y² + 0.65 x²"| PH["Phantom Harmonics\n(680Hz HPF -> 3.2kHz LPF)"]
        ADDY -->|"-next_y > clearance"| BZ["C1 Fret Buzz\n(2.2..3.0kHz 2-Pole BP)"]
        SQ["Sweeping 2-Formant Squeak\n(~2.3kHz + ~3.7kHz)"] --> BSUM["Bridge Force Out"]
        LIFT["C1 Chord-Change Lift Puff\n(880Hz LPF)"] --> BSUM
        XF["C1 Critically-Damped\nCrossfade Tail"] --> BSUM
        BR --> BSUM
        PH --> BSUM
        BZ --> BSUM
    end
```

### 2.3 ボディ分割畳み込み・デュアルマイク・8ch FDN アーキテクチャ

```mermaid
flowchart LR
    IN["drive = bf × g_body + tap_lpf2 × 1.90"] --> P0["Partition 0: taps 0..127\nDirect Time-Domain FIR\n(0-Sample Latency)"]
    IN --> STG["128-Sample Framing\n256-pt Radix-2 FFT"]
    STG --> FDL["Frequency Delay Line\n(47 Partitions: taps 128..6143)"]
    FDL --> MAC["Complex MAC × IR_L/R\n+ 256-pt IFFT (Overlap-Save)"]

    P0 --> SUMIR["ir_l, ir_r"]
    MAC --> SUMIR

    SUMIR --> PROX["Mic Weight & 185 Hz\nSoundhole Proximity Shelf (L)"]
    PROX --> ITD["260 Hz Crossover\nHF-Only ITD (0.12..0.34 ms)"]
    ITD --> MS["M/S Width + Per-String Tilt\n+ Direct Saddle Blend"]
    MS --> EQ["A0 Peaking Biquad\n+ 2.1 kHz High-Shelf"]

    EQ -->|"Dry Body L/R"| MIXOUT["Room Wet Mix\n+ 18 Hz DC Blocker"]
    EQ -->|"HP 130Hz + LP"| DIFF["3-Stage Schroeder Diffuser\n(3.1 / 5.4 / 7.9 ms)"]
    DIFF --> ER["2.2 kHz LPF +\n4-Tap Asymmetric Booth ER"]
    DIFF --> FDN["Modulated 8ch Hadamard FDN\n(15.5..44.2 ms, 0.19..0.53 Hz LFO)"]
    ER --> MIXOUT
    FDN --> MIXOUT
```

---

## 3. 物理モデル数理仕様

本章のすべての式・定数は `crates/guitar-phys-core/src/` および `tools/generate_body_irs.py` の現行実装（v0.1.4）と厳密に一致する。サンプリング周波数を $f_s$（Hz）、1 次ローパス係数を $a(f_c) = \mathrm{clamp}(e^{-2\pi f_c / f_s},\, 0,\, 0.9999)$ と表記する。

### 3.1 ピッチ制御・フレットディテント・張力グライド・偏波デチューン

1. **スライド／グリッサンドの $C^\infty$ フレット通過ディテント**  
   内部線形ピッチ $p[n]$（MIDI セミトーン）が目標ピッチへ向かって移動中、フレット付きギター特有の「整数フレット近傍での滞留とフレット間での素早い移動」を次の $C^\infty$ 写像で表現する（`Slide`: $\alpha = 0.54$、所要 $52\,\text{ms}$；`Gliss`: $\alpha = 0.36$、所要 $85\,\text{ms}$）。
   $$p_{\text{slide}}[n] = p[n] - \frac{\alpha \cdot \mathrm{fade}[n]}{2\pi}\sin\!\bigl(2\pi p[n]\bigr), \qquad \mathrm{fade}[n] = \mathrm{clamp}\!\bigl(2|p_{\text{target}} - p[n]|,\, 0,\, 1\bigr)$$

2. **リップルフリー張力ピッチグライド**  
   瞬時振幅 $A[n] = |y[n]| + |x[n]|$ を 2 段カスケード $6.5\,\text{Hz}$ 1 次 LPF（時定数 $24\,\text{ms} \times 24\,\text{ms}$）で平滑化したエンベロープ $E[n]$ により、$2 f_0$ 周期リップル由来の FM バズを排除しつつ強奏時の張力上昇ピッチ沈み込みを算出する。
   $$\Delta_{\text{glide}}[n] = \mathrm{clamp}\!\bigl(22.0\, E[n]\, p_{\text{glide}}\, \Delta_{\max},\; 0,\; \Delta_{\max}\bigr) \quad [\text{cent}]$$

3. **総合ピッチと垂直偏波 $y$・水平偏波 $x$ の基本周波数**  
   $$p_{\text{total}}[n] = \mathrm{clamp}\!\left(p_{\text{slide}}[n] + b[n] + v[n] + \frac{\Delta_{\text{drift}} + \Delta_{\text{glide}}[n]}{100},\; 26,\; 112\right)$$
   $$f_{0,y} = 440 \cdot 2^{(p_{\text{total}} - 69)/12}, \qquad P_y = \frac{f_s}{f_{0,y}}$$
   ここで $b[n]$ は約 $1.4\,\text{ms}$ 平滑化されたピッチベンド（semitone）、$v[n] = \sin(\phi_v[n]) \cdot \frac{\text{vibrato\_depth}}{100} \cdot e_v[n]$ はビブラート変調である。  
   水平偏波 $x$ は垂直偏波 $y$ に対して微小デチューン $\delta$（ピッチ反比例スケール $\mathrm{clamp}(240 / \max(f_{0,y}, 120), 0.38, 1.0)$ を乗じた `pol_detune_cents`）を持ち、2 次テイラー展開（誤差 $< 10^{-8}$）で計算される。
   $$\delta = \frac{\ln 2}{1200}\,\Delta_{\text{pol}} \cdot s_{\text{detune}}, \qquad f_{0,x} = f_{0,y}\left(1 + \delta + \frac{1}{2}\delta^2\right), \qquad P_x = P_y\left(1 - \delta + \frac{1}{2}\delta^2\right)$$

---

### 3.2 デュアル偏波ウェーブガイド・ループ方程式

#### (1) 4 点 3 次ラグランジュ分数遅延補間
実数遅延長 $D \in [3.0,\, 4088.0]$ を整数部 $M = \lfloor D \rfloor$ と小数部 $\mu = D - M \in [0, 1)$ に分解し、リングバッファ $r[\cdot]$（長 $N = 4096$）から隣接 4 点を読み出して 3 次多項式補間を行う。
$$y_0 = r[w - M + 1], \quad y_1 = r[w - M], \quad y_2 = r[w - M - 1], \quad y_3 = r[w - M - 2]$$
$$y_{\text{del}}[n] = c_0(\mu) y_0 + c_1(\mu) y_1 + c_2(\mu) y_2 + c_3(\mu) y_3$$
$$c_0(\mu) = -\frac{\mu(\mu-1)(\mu-2)}{6}, \quad c_1(\mu) = \frac{(\mu+1)(\mu-1)(\mu-2)}{2}, \quad c_2(\mu) = -\frac{(\mu+1)\mu(\mu-2)}{2}, \quad c_3(\mu) = \frac{(\mu+1)\mu(\mu-1)}{6}$$

#### (2) 3 帯域受動ループ損失フィルタ
物理弦の減衰を「低域放射損失・中域空気粘性損失・高域 $f^2$ 内部摩擦」の 3 機構へ分離する。

1. **広帯域 1 周回放射ゲイン（$T_{60}$ 変換）**  
   $$g_{y/x} = \mathrm{clamp}\!\left(\exp\!\left(-\frac{\ln 1000}{\max(T_{60,y/x} f_{0,y/x},\, 0.5)}\right),\; 0.15,\; g_{\max,y/x}\right)$$
   ここで $\ln 1000 \approx 6.907755$、$g_{\max,y} = 0.9997$、$g_{\max,x} = 0.9998$。ステップ音切れを防ぐため、$g_{y/x}$ および高域損失係数 $h_{y/x}$ は約 $3.8\,\text{ms}$（$42\,\text{Hz}$ 1 次 LPF）で平滑化される。また、開放弦（ボーンナット: 高域吸収係数 `0.94`, 損失係数 `0.96`）と押弦（金属フレット＋指先肉: 高域吸収係数 `1.03..1.21`, 損失係数 `1.02 + 0.01·fret`）の減衰差を反映する。
2. **2 段カスケード 1 次ローパスフィルタ**（各段係数 $h_s \in [0.006, 0.44]$）
   $$H_{\text{LP}}(z) = \left(\frac{1 - h_s}{1 - h_s z^{-1}}\right)^2, \qquad \tau_{\text{lp}} = \frac{2 h_s}{1 - h_s}$$
3. **対称 3 タップ $f^2$ 内部摩擦 FIR フィルタ**  
   サンプルレート比 $s_{\text{fric}} = \mathrm{clamp}\!\bigl((f_s / 48000)^2,\, 0.25,\, 4.0\bigr)$ を乗じた係数 $\alpha_{\text{fric}} \in [0.003, 0.15]$ により、任意のサンプルレートで物理的な $\propto f^2$ 高域ロールオフと厳密 $1.0$ サンプルの直線位相遅延を両立する。
   $$H_{\text{fric}}(z) = \alpha_{\text{fric}} + (1 - 2\alpha_{\text{fric}}) z^{-1} + \alpha_{\text{fric}} z^{-2}$$
   $$\left|H_{\text{fric}}(e^{j\omega})\right| = 1 - 4\alpha_{\text{fric}}\sin^2\!\left(\frac{\omega}{2}\right) \approx 1 - \alpha_{\text{fric}}\omega^2, \qquad \tau_{\text{fric}} = 1.0 \;\text{[samples]}$$

#### (3) ハイブリッド分散オールパスフィルタとサブセント遅延補償
弦の曲げ剛性による非調和倍音ストレッチ
$$f_k = k f_0 \sqrt{1 + B k^2}$$
は有効弦長短縮則 $B \propto 1 / L^2$ に従い、フレット番号に対して $s_{\text{fret}} = \mathrm{clamp}(2^{\text{fret}/7.5},\, 1.0,\, 3.2)$ でスケールする。分散係数
$$c = -\mathrm{clamp}\!\bigl(1050\, B\, p_{\text{inharm}}\, s_{\text{fret}}\, s_{\text{alloy}},\; 0,\; 0.24\bigr), \qquad r_2 = \mathrm{clamp}\!\bigl(1.15(-c),\; 0,\; 0.30\bigr)$$
を用い、**1 次オールパス 2 段**と**低域極（$f_p = 480\,\text{Hz}$, $\theta_p = 2\pi f_p / f_s$）を持つ 2 次バイカッドオールパス 1 段**を直列接続する。
$$H_{\text{AP1}}(z) = \frac{c + z^{-1}}{1 + c z^{-1}}, \qquad H_{\text{AP2}}(z) = \frac{a_2 + a_1 z^{-1} + z^{-2}}{1 + a_1 z^{-1} + a_2 z^{-2}} \quad \bigl(a_1 = -2 r_2 \cos\theta_p,\; a_2 = r_2^2\bigr)$$
基音角周波数 $\omega_0 = 2\pi f_{0,y} / f_s$ における厳密位相遅延は次の通りであり、総遅延 $D_{y/x}$ から差し引くことで全音域サブセントの音程精度を保証する。
$$\tau_{\text{ap1}}(\omega_0) = 1 - \frac{2}{\omega_0}\arctan\!\left(\frac{c\sin\omega_0}{1 + c\cos\omega_0}\right)$$
$$\tau_{\text{ap2}}(\omega_0) = 2 - \frac{2}{\omega_0}\arctan\!\left(\frac{a_1\sin\omega_0 + a_2\sin 2\omega_0}{1 + a_1\cos\omega_0 + a_2\cos 2\omega_0}\right)$$
$$\tau_{\text{disp}}(\omega_0) = 2\tau_{\text{ap1}}(\omega_0) + \tau_{\text{ap2}}(\omega_0) + 1.0$$
$$D_y = \mathrm{clamp}\!\bigl(P_y - \tau_{\text{lp},y} - \tau_{\text{disp}}(\omega_0),\; 4.0,\; 4086\bigr), \qquad D_x = \mathrm{clamp}\!\bigl(P_x - \tau_{\text{lp},x} - \tau_{\text{disp}}(\omega_0),\; 4.0,\; 4086\bigr)$$

#### (4) ピッチ正規化エネルギー保存偏波結合とループ更新
垂直・水平偏波間の結合角 $\theta$ を基音周波数 $f_{0,y}$ に反比例させて単位時間あたりの回転速度（rad/s）を全フレットで一定に保ち、高フレット保持音での高速位相打ち消し（うねり爆発）を防止する。
$$\theta = \mathrm{clamp}\!\left(\frac{72.0\, \kappa_{\text{pol}}\, (0.30 + 1.15\, p_{\text{pol}})}{\max(f_{0,y},\, 60.0)},\; 0,\; 0.008\right)$$
$$\begin{pmatrix} y_{\text{rot}}[n] \\ x_{\text{rot}}[n] \end{pmatrix} = \begin{pmatrix} 1 - \frac{1}{2}\theta^2 & \theta \\ -\theta & 1 - \frac{1}{2}\theta^2 \end{pmatrix} \begin{pmatrix} y_{\text{filt}}[n] \\ x_{\text{filt}}[n] \end{pmatrix}$$
リングバッファへ書き込む次サンプルは、通常振幅（$|z| \le 2.5$）では完全線形とし、異常大入力時のみ $C^1$ 連続ガード $\mathrm{guard}(z) = \mathrm{sgn}(z)\bigl(2.5 + \tanh(|z| - 2.5)\bigr)$ で数値発散を防ぐ。
$$y_{\text{next}}[n] = \mathrm{guard}\!\bigl(y_{\text{rot}}[n] + e_y[n] + 0.75\, u_{\text{symp}}[n]\bigr), \qquad x_{\text{next}}[n] = \mathrm{guard}\!\bigl(x_{\text{rot}}[n] + e_x[n] + 0.25\, u_{\text{symp}}[n]\bigr)$$

---

### 3.3 励振モデル・ピッキング位置コム・ゼロクリック遷移

1. **スリップ・リリース非対称速度パルス**  
   正規化位相 $\phi \in [0, 1]$、スリップ切替比 $\rho \in [0.68, 0.865]$（デフォルト `0.84`）に対し、前半はエルミート 3 次曲線で張力を蓄積し、後半で 2 次曲線により急速に離弦する（面積正規化 $A_{\text{norm}} = \mathrm{clamp}(0.0012 f_s / N_{\text{exc}}, 0.72, 1.32)$ 付き）。
   $$s(\phi) = \begin{cases} \left(\dfrac{\phi}{\rho}\right)^2 \left(3 - 2\dfrac{\phi}{\rho}\right), & 0 \le \phi < \rho \\[8pt] \left(\dfrac{1-\phi}{1-\rho}\right)^2, & \rho \le \phi \le 1 \end{cases}$$
   このパルスは 2 極励振 LPF（第 1 極 $a_1 = a(f_{\text{lpf}})$、第 2 極 $a_2 = 0.42 a_1$）で整形される。アップストローク（`PickDirection::Up`）では初期変位極性を反転（$e_y \to -e_y$、$e_x \to -0.75 e_x$）し、接触幅を `0.89x`、LPF を `1.06x` としてダウン／アップの物理的非対称性を再現する。

2. **2 段階「指腹 → 爪」離弦モデル**  
   指弾き（`finger_mix > 0.15` / `Finger` / `Thumb`）では、指腹パルス開始から $0.32\text{–}0.78\,\text{ms}$ 遅延させて第 2 ステージの爪エッジ離弦パルス（Hann 2 乗窓付き帯域制限波形）を重畳する。
   $$e_{\text{nail}}(u) = \mathrm{LPF}_{\text{nail}}\!\Bigl(g_{\text{nail}}\,\sin^2(\pi u)\,\bigl[\sin(\psi u) + 0.28\sin(1.55\,\psi u)\bigr]\Bigr), \qquad u \in [0, 1]$$

3. **動的ピッキング位置コムフィルタ ＆ ハーモニクス強化コム**  
   弦長比 $\beta \in [0.05, 0.50]$ におけるピッキング反射を遅延線長 $\beta D_y$ のフィードフォワードコムで表現する。接触幅の狭いハードピックでは $\alpha_{\text{comb}} \approx 0.93$、広い指腹では $\approx 0.68$、ハーモニクスでは $0.58$ へ動的制御する。
   $$e_{\text{comb}}[n] = e[n] - \alpha_{\text{comb}}\, e\bigl[n - \beta D_y\bigr], \qquad \bigl|H_{\text{comb}}(\omega)\bigr| = \sqrt{1 + \alpha_{\text{comb}}^2 - 2\alpha_{\text{comb}}\cos(\omega\beta D_y)}$$
   ハーモニクス奏法時はさらに倍音基音周期 $D_h = f_s / f_{\text{harm}}$ の減衰型強化コム $e_{\text{final}}[n] = 0.78\bigl(e_{\text{comb}}[n] + m_h[n]\, e[n - D_h]\bigr)$（初期 $m_h[0] = 0.36$）を付加する。

4. **$C^1$ 連続臨界減衰クロスフェードテール（ゼロクリック切替）**  
   フレット変更・ハンマリング・プリング・ハードミュート・同一フレット再ピッキング（アクティブ長全体へ係数 `0.46` を均一乗算）で波形が途切れる際、直前値 $y_0$ と直前傾き $v_0 = y[-1] - y[-2]$ を一致させた臨界減衰 2 次系で滑らかに減衰させる（減衰率 $r = e^{-1/(0.00103 f_s)}$）。
   $$y_{\text{tail}}[n] = r\bigl(y_{\text{tail}}[n-1] + v_{\text{tail}}[n-1]\bigr), \qquad v_{\text{tail}}[n] = r\, v_{\text{tail}}[n-1]$$
   初期条件 $y_{\text{tail}} \leftarrow y_{\text{tail}} + \gamma y_0$, $v_{\text{tail}} \leftarrow v_{\text{tail}} + \gamma v_0 + (1 - r)\gamma y_0$ により、$n=0$ で値・1 階微分ともに連続（$C^1$）となりクリックノイズを完全に排除する。

---

### 3.4 モード選択的ボディ連成・ファントム倍音・非線形付帯音

1. **モード選択的弦–ボディアドミタンス連成（A0 / T(1,1) / B1）**  
   弦の基音 $f_{0,y}$ または第 2 倍音 $2 f_{0,y}$ がボディ低次モード $f_m \in \{f_{A0}, f_{T(1,1)}, f_{B1}\}$（`body_size` と `body_wood` でスケール済）に近接すると、ローレンツ型結合係数 $\kappa_{\text{body}}$（$Q \approx 8$, 帯域 $B_m = 0.125 f_m$, 重み $w = [0.14, 0.16, 0.09]$）が増加し、$T_{60,y} \propto (1+\kappa_{\text{body}})^{-1}$ の減衰促進とブリッジ放射増大を生じる。
   $$\kappa_{\text{body}} = \mathrm{clamp}\!\left(\sum_{m=0}^{2} w_m \left[\frac{1}{1 + \left(\frac{f_{0,y} - f_m}{B_m}\right)^2} + \frac{0.35}{1 + \left(\frac{2 f_{0,y} - f_m}{B_m}\right)^2}\right],\; 0,\; 0.22\right)$$

2. **ブリッジ出力と帯域制限ファントム倍音（縦振動・張力変調）**  
   横振動による張力変調（2 乗項 $q[n] = \min(y^2[n] + 0.65 x^2[n],\, 1.6)$）を $680\,\text{Hz}$ HPF → $3.2\,\text{kHz}$ LPF の 2 極帯域制限フィルタへ通し、DC・低域濁り・エイリアシングを防ぎつつ強奏時の倍音和差（ファントム倍音）をブリッジ力へ注入する。
   $$F_{\text{raw}}[n] = \Bigl(\bigl(0.76\, y[n] + 0.24\, x[n]\bigr)\, Y_{\text{bridge}}(1 + 0.35\,\kappa_{\text{body}}) + g_{\text{phantom}}\,\mathrm{BPF}_{680\text{–}3200}\bigl(q[n]\bigr)\Bigr)\cdot m_{\text{mute}}[n]$$
   ここでハードミュート時の $m_{\text{mute}}[n]$ は $C^1$ 連続な Raised Cosine 窓 $\frac{1}{2}\bigl(1 + \cos(\pi u)\bigr)$ である。最終的な弦ブリッジ出力は次式で与えられる。
   $$F_s[n] = F_{\text{raw}}[n] + y_{\text{tail}}[n] + y_{\text{squeak}}[n] + y_{\text{buzz}}[n] + y_{\text{air}}[n] + y_{\text{lift}}[n]$$

3. **フレットビビり（$C^1$ 2 次立ち上がり）・スイープ 2 フォルマント指擦れ・離弦パフ**
   - **フレットビビり**: 垂直変位 $-y[n]$ がクリアランス $d_{\text{clear}} = \mathrm{clamp}(1.36 - 0.92 p_{\text{buzz}} - 0.06 w_{\text{wound}},\, 0.36,\, 1.38)$ を超過したときのみ $e_{\text{target}} \propto \max(0, -y[n] - d_{\text{clear}})^2$ でエンベロープを駆動し、弦別中心周波数 $f_{\text{bz}} = 2200 + 160(5 - s)\,\text{Hz}$ ($Q=3.8$) の 2 極共振器で金属接触バーストを生成する。
   - **スイープ 2 フォルマント指擦れ**: 巻弦のスライド／大移動／離弦時に $f_1 \approx 0.70 f_{\text{sq}}$ ($Q_1 \approx 0.48 Q_{\text{sq}}$) と $f_2 \approx 1.14 f_{\text{sq}}$ ($Q_2 \approx 0.54 Q_{\text{sq}}$) の並列 2 極共振器を駆動。スライド方向・速度に応じた周波数スイープ $w(1 + \sigma)$ を 2 次テイラー近似 $\cos(w + \Delta w) \approx \cos w \cdot (1 - \frac{1}{2}\Delta w^2) - \sin w \cdot \Delta w$ により毎サンプル三角関数ゼロで計算する。
   - **コードチェンジ離弦パフ**: 押弦ノート解放時に開放弦基音＋第 2 倍音を帯びた $14\,\text{ms}$ の $\sin^2(\pi u)$ 窓付き信号（$880\,\text{Hz}$ LPF 経由）を微弱出力する。

---

### 3.5 弦間ブリッジ共鳴 ＆ 双方向 A0 / T(1,1) ボディ連成

各弦 $s \in \{0,\dots,5\}$ の出力 $F_s[n]$ を $950\,\text{Hz}$ 1 次 LPF で平滑化した $\tilde{F}_s[n]$ の総和から **自弦成分を除外** することで自己発振を物理的に遮断する。同時に総ブリッジ力 $F_{\text{sum}}[n-1] = \sum_{j=0}^{5} F_j[n-1]$ で 2 本のユニティピーク 2 極バンドパス共振器（Helmholtz A0: $Q_0=7$、トップ板 T(1,1): $Q_1=9$）を駆動し、**パッシブ符号（負帰還インピーダンス負荷）** で各弦へ帰還する。

$$H_m(z) = \frac{\frac{1 - r_m^2}{2}\,(1 - z^{-2})}{1 - 2 r_m \cos(\omega_m) z^{-1} + r_m^2 z^{-2}}, \qquad r_m = \exp\!\left(-\frac{\pi f_m}{Q_m f_s}\right), \quad m \in \{A_0, T(1,1)\}$$

$$u_{\text{symp},s}[n] = g_{\text{symp}} \sum_{j \neq s} \tilde{F}_j[n-1] - Y_{\text{bridge},s} \cdot \mathrm{clamp}\!\Bigl(g_{\text{fb}}\bigl(0.56\, y_{A0}[n] + 0.44\, y_{T1}[n]\bigr),\; -0.045,\; 0.045\Bigr)$$

また、ブリッジサドル上の物理的な弦配置（1 弦高音側 $+1.0$ 〜 6 弦低音側 $-1.0$、`STRING_PAN = [+1.0, +0.6, +0.2, -0.2, -0.6, -1.0]`）に基づく空間チルト成分
$$F_{\text{tilt}}[n] = \sum_{s=0}^{5} \mathrm{pan}_s \cdot F_s[n]$$
を `BodyConvolver` へ同時に供給し、FFT コスト増なしで弦別の立体分離とストロークの左右掃引感を得る。

---

### 3.6 ボディ共鳴 IR 物理合成・分割畳み込み・トーンウッド／弦素材・空間処理

#### (1) 因果最小位相 6144-tap (128.0 ms) ステレオ Body IR の物理合成
`tools/generate_body_irs.py` は 4 モデル × 2 トーンウッド（Rosewood / Mahogany）の計 **8 本** の 48 kHz ステレオ IR を以下の手順でオフライン物理合成する。

1. **モーダル重畳（低次結合モード 8〜9 個 ＋ 高密度プレートモード約 390 個, $770\text{–}11400\,\text{Hz}$）**  
   各モード $k$（周波数 $f_k$, 品質係数 $Q_k$, 目標振幅 $A_k$, 左右マイク結合係数 $w_{L/R,k}$, 曲げ波分散到達時間 $n_{0,k}$）の減衰正弦波をスペクトルピーク正規化係数 $2\sigma_k$（$\sigma_k = \pi f_k / (Q_k f_s)$）付きで重畳する。
   $$h_{L/R}^{\text{raw}}[n] = h_{\text{direct},L/R}[n] + \sum_{k} 2\sigma_k A_k w_{L/R,k}\, e^{-\sigma_k (n - n_{0,k})} \sin\!\bigl(\omega_k (n - n_{0,k}) + \phi_{L/R,k}\bigr)\, u[n - n_{0,k}]$$
2. **テール高域吸音ブレンド**  
   開始時刻 $t_{\text{start}}$（Rosewood: `5.2 ms` / `1420 Hz` LPF、Mahogany: `3.6 ms` / `1120 Hz` LPF）以降を滑らかに 1 次 LPF 出力へブレンドし、高域の粒状テイルを除去する。
3. **8192 点ゼロパディング実ケプストラム（Real Cepstrum）因果最小位相補正**  
   目標伝達関数 $G_{\text{target}}(\omega)$ と $0.95$ オクターブ平滑スペクトル $\bar{M}(\omega)$ の補正比 $C(\omega) = \mathrm{clamp}(G_{\text{target}}(\omega)/\bar{M}(\omega),\, 0.18,\, 3.8)$ に対し、実ケプストラムに因果リフタ $\mathcal{L}_{\text{causal}}$（$n=0, N/2$ は $1$ 倍、$1 \le n < N/2$ は $2$ 倍、$n > N/2$ は $0$）を適用して最小位相フィルタ $H_{\min}(e^{j\omega})$ を生成・乗算する。これによりゼロ位相プリリンギングを完全に排除し、$t=0$ のアタック立ち上がりを鋭く保つ。
   $$H_{\min}(e^{j\omega}) = \exp\!\Bigl(\mathcal{F}\bigl\{\mathcal{L}_{\text{causal}}\,\mathcal{F}^{-1}\{\ln C(\omega)\}\bigr\}\Bigr)$$
4. **DC 除去・Raised Cosine 末尾フェード（512 samples）＆ 1/3 オクターブエネルギー正規化**  
   $100\text{–}5500\,\text{Hz}$ の 12 帯域平均 RMS 振幅を `1.55` に正規化し、ピーク正規化 `i16` 配列として静的に内蔵する。

#### (2) トーンウッド（`body_wood`）と弦素材（`string_material`）の物理モデル差分

| 要素 | 選択肢 | 物理パラメータ・IR への作用（デフォルト基準比） |
| --- | --- | --- |
| `body_wood` (ID 36) | `rosewood` | Rosewood 専用 6144-tap IR ロード。深い A0・僅かなミッドスクープ・高 Q による長い高域倍音カーテン。 |
| `body_wood` (ID 36) | `mahogany` | Mahogany 専用 6144-tap IR ロード：A0 $+3.2\%$ / T(1,1) $+2.0\%$ / B1 $+5.5\%$、低域 Q `0.78x`、中域（中心 $640\,\text{Hz}$）$+2.3\,\text{dB}$・低次ダイポール振幅 `1.24x`、$1.8\,\text{kHz}$ 以上の高域内部減衰強化（低 Q 指数 $0.68$＋$1120\,\text{Hz}$ / $3.6\,\text{ms}$ テール吸音）、直接過渡 `1.12x`。さらに弦間共鳴 `0.84x`、双方向 A0/T(1,1) 帰還 `0.88x` へタイト化。 |
| `string_material` (ID 37) | `phosphor_bronze` | 基準特性（92/8 銅錫＋リン）。温かく中域が豊かなバランスと滑らかな高次倍音。 |
| `string_material` (ID 37) | `bronze_80_20` | 巻弦係数 $w \in [0, 1]$ で重み付け（80/20 真鍮巻線）：励振パルス幅 $(1 - 0.08w)$、励振 LPF $(1.04 + 0.18w)$、ピックノイズ $(1 + 0.22w)$、爪エッジ $(1.03 + 0.12w)$、高域ループ損失 $h_y(1 - 0.16w)$・$h_x(1 - 0.14w)$、$T_{60}$ 僅少短縮 $(1 - 0.06w)$、内部摩擦 $(1 + 0.08w)$、分散剛性 $(1 + 0.10w)$、ファントム倍音 $(1 + 0.18w)$、指擦れフォルマント $+7\%$。 |

#### (3) ゼロレイテンシ分割畳み込みと `body_size` 時間軸ワープ
ボディ駆動信号 $x[n] = g_{\text{body}} F_{\text{sum}}[n] + 1.90\,\mathrm{LPF}_{390}^2(T_{\text{tap}}[n])$ を Partition 0（直接時間領域 FIR, $L=128$）と Partitions $1\dots 47$（256 点 Radix-2 Overlap-Save FFT 周波数遅延線）でゼロレイテンシ畳み込みする。
$$y_{\text{IR},L/R}[n] = \underbrace{\sum_{k=0}^{127} h_{L/R}[k]\, x[n-k]}_{\text{Partition 0 (Direct FIR, Latency = 0)}} + \underbrace{\sum_{p=1}^{47} \mathcal{F}_{256}^{-1}\!\bigl\{X_{m-p} \odot H_{p,L/R}\bigr\}\bigl[128 + (n \bmod 128)\bigr]}_{\text{Partitions 1..47 (Overlap-Save FDL)}}$$
$f_s \neq 48\,\text{kHz}$ または `body_size` $s_{\text{body}} \neq 0.56$ の場合、時間軸ワープ比
$$\text{ratio} = \frac{48000}{f_s}\bigl(1 + 0.16(0.56 - s_{\text{body}})\bigr)$$
およびダウンサンプリング時のアンチエイリアシング遮断 $f_c = \min(1.0,\, 0.96/\text{ratio})$ を用いて **8 タップ Hann 窓付き帯域制限 sinc 補間**（半径 $R = 4$）で IR を再リサンプリング・再パーティション化する。

#### (4) 周波数依存デュアルマイク・M/S・ボディ EQ・3 段ディフューザ＋ER＋8ch Hadamard FDN
1. **デュアルマイク近接効果 ＆ $> 260\,\text{Hz}$ ITD**:  
   サウンドホール側（L: 重み $1.15 - 0.35 m_b$）へ $185\,\text{Hz}$ 近接効果ローシェルフ $m_L^{\text{prox}} = m_L + 0.22(1 - m_b)\,\mathrm{LPF}_{185}(m_L)$ を適用。さらに $260\,\text{Hz}$ クロスオーバーで低域（モノ位相完全整合）と高域を分離し、高域のみに `stereo_width` 連動の微小 ITD（スパン $0.12 + 0.22 w_{\text{st}}\,\text{ms}$）を付与する。
2. **M/S 幅・弦別チルト・ダイレクトサドル混合・EQ**:  
   $M = \frac{1}{2}(m_L + m_R)$、$S = \frac{1}{2}(m_L - m_R)(0.20 + 1.25 w_{\text{st}})$ に弦別チルト $\pm 0.085 w_{\text{st}} F_{\text{tilt}}$ とダイレクトサドル成分を加え、`body_air_resonance` 連動の Helmholtz A0 ピーキング・バイカッド（$Q=3.2$, $\pm 4.2\,\text{dB}$）および `body_brightness` 連動の $2.1\,\text{kHz}$ 1 次ハイシェルフを適用する。
3. **3 段 Schroeder ディフューザ ＋ コムレス ER ＋ 変調 8ch Hadamard FDN**:  
   $130\,\text{Hz}$ HPF と吸音 LPF を通過した信号を 3 段オールパスディフューザ（$3.11 / 5.37 / 7.89\,\text{ms} \times s_{\text{delay}}$、フィードバック係数 $g = 0.56, 0.52, 0.48$）へ入力する。
   $$H_{\text{diff},i}(z) = \frac{g_i + z^{-L_i}}{1 + g_i z^{-L_i}}$$
   拡散後信号から $2.2\,\text{kHz}$ LPF 経由の 4 タップ非対称ブース ER（L: $6.81, 11.29, 15.73, 21.41\,\text{ms}$、R: $7.93, 12.61, 17.23, 22.97\,\text{ms}$）を取り出すとともに、8 本の素数長遅延線（$15.53\text{–}44.21\,\text{ms} \times s_{\text{delay}}$、0.19–0.53 Hz の 8 相正弦波遅延変調 $\pm 4$ サンプル付き）と木質吸音 LPF、直交 $8\times 8$ Walsh-Hadamard 行列 $\mathbf{M} = \frac{1}{\sqrt{8}}\mathbf{H}_8$ による FDN で残響を生成する。
   $$s_{\text{delay}} = 0.70 + 0.62\, r_{\text{sz}}, \qquad T_{60,\text{room}} = 0.19 + 0.24\, r_{\text{sz}} + 0.52\, r_{\text{sz}}^2 \;\text{[s]}$$
   $$g_k = \mathrm{clamp}\!\left(\exp\!\left(-\frac{6.907755\, d_k}{T_{60,\text{room}} f_s}\right),\; 0.15,\; 0.90\right), \qquad \mathbf{m}[n] = \frac{1}{\sqrt{8}}\mathbf{H}_8 \bigl(\mathbf{g} \odot \mathbf{y}_{\text{lp}}[n]\bigr)$$
   最終的に $18\,\text{Hz}$ 1 次 DC ブロッカ $H_{\text{DC}}(z) = \frac{1 - z^{-1}}{1 - r_{\text{dc}} z^{-1}}$（$r_{\text{dc}} = e^{-2\pi \cdot 18 / f_s}$）を通過する。

---

### 3.7 出力ダイナミクス（True-RMS オプティカル・ピークリミッタ・$C^1$ ソフトシーリング）

1. **ステレオリンク True-RMS オプティカルレベラー**  
   ドライブ $d_{L/R}[n] = 0.84\, g_{\text{master}}[n]\, y_{L/R}[n]$ に対し、両チャネル最大瞬時電力 $p[n] = \max(d_L^2[n], d_R^2[n])$ を $28\,\text{ms}$ 時定数で積分した $E_{\text{rms}}[n]$ から、閾値 $\theta_{\text{rms}} = 0.095$（$-20.4\,\text{dBFS}$）超過時のみパワー領域で滑らかにゲインを低減し（$18\,\text{ms}$ アタック / $220\,\text{ms}$ リリース）、メイクアップゲイン `1.15x` を掛ける。
   $$G_{\text{target}}[n] = \begin{cases} 1, & E_{\text{rms}}[n] \le \theta_{\text{rms}}^2 \\[6pt] \mathrm{clamp}\!\left(\dfrac{1}{1 + 0.32\left(E_{\text{rms}}[n]/\theta_{\text{rms}}^2 - 1\right)},\; 0.45,\; 1.0\right), & E_{\text{rms}}[n] > \theta_{\text{rms}}^2 \end{cases}$$

2. **透明ピークリミッタ ＆ $C^1$ 連続緊急ソフトシーリング**  
   メイクアップ後信号の瞬時ピーク $\max(|m_L|, |m_R|)$ を瞬時捕捉・$180\,\text{ms}$ リリースで追跡し、閾値 $\theta_{\text{pk}} = 0.63$ 超過時に $G_{\text{pk}} = \mathrm{clamp}(\theta_{\text{pk}} / P_{\text{env}},\, 0.35,\, 1.0)$ を $0.12\,\text{ms}$ アタック / $180\,\text{ms}$ リリースで適用する。最終段に $T = 0.82$, $C = 0.96$ の $C^1$ 連続ソフトシーリングを配置し、通常・強奏域では完全線形を維持しつつ緊急クリップを防ぐ。
   $$y_{\text{out}}(x) = \begin{cases} x, & |x| \le T \\[6pt] \mathrm{sgn}(x)\left(T + (C - T)\tanh\!\left(\dfrac{|x| - T}{C - T}\right)\right), & |x| > T \end{cases}$$

---

### 3.8 ヒューマン・ストローク物理モデル (`strum.rs`)

コードストローク（$K$ 本発音）の総掃引時間 $T_{\text{sweep}}$ と各弦発音タイミング $t_k$（$u_k = k / \max(K-1, 1) \in [0, 1]$）は次の物理経験則で決定論的に計算される。

$$T_{\text{base}} = 58.0 \cdot 2^{-2.15\, s_{\text{speed}}} \;\text{[ms]}$$
$$M_{\text{tempo}} = 1 + \Bigl(\mathrm{clamp}\bigl(2^{0.82(100 - \text{BPM})/72},\, 0.52,\, 1.85\bigr) - 1\Bigr)\, s_{\text{sync}}, \qquad M_{\text{vel}} = 1 + (0.68 - v_{\text{eff}})\, 0.72\, s_{\text{vel}}$$
$$T_{\text{sweep}} = \mathrm{clamp}\!\left(T_{\text{base}}\, M_{\text{tempo}}\, M_{\text{vel}}\, M_{\text{style}}\, M_{\text{dir}}\, \frac{K - 1}{5}\, M_{\text{human}},\; 0,\; 260\right) \times 10^{-3} \;\text{[s]}$$
$$t_{\text{norm}}(u) = \mathrm{clamp}\!\bigl(u + 0.34\,\kappa_{\text{curve}}\, u(1 - u),\; 0,\; 1\bigr), \qquad \Delta t_k = \Delta t_{\text{groove}} + t_{\text{norm}}(u_k)\, T_{\text{sweep}} + \Delta t_{\text{str},k}$$

ここでアップストロークでは $M_{\text{dir}} = 0.84$ かつ高音側 `strum_up_strings` 本を優先対象とする。またコードチェンジ直前の左手離弦ギャップは次式で与えられる（バレーコード判定時は $M_{\text{barre}} = 1.30$、それ以外は $1.0$）。
$$T_{\text{lift}} = \mathrm{clamp}\!\left((0.010 + 0.024\, g_{\text{gap}})\,\mathrm{clamp}\!\left(\frac{110}{\text{BPM}},\, 0.55,\, 1.55\right) M_{\text{barre}},\; 0.008,\; 0.048\right) \;\text{[s]}$$

---

## 4. ギターモデル・ファクトリプリセット仕様

### 4.1 物理ベースモデル（全 4 モデル）

| Model Enum (`guitar_model`) | 表示名 | 基準ボディモード（Rosewood 時） | 音響キャラクター・想定用途 |
| --- | --- | --- | --- |
| `steel_dreadnought` (`0`) | Steel Dreadnought | A0 ≈ 98 Hz / T(1,1) ≈ 192 Hz / B1 ≈ 250 Hz | スプルース表板ドレッドノート（Martin D-28 / D-18 系）。伴奏ストローク・弾き語り向け。 |
| `steel_fingerstyle` (`1`) | Steel Fingerstyle OM | A0 ≈ 103 Hz / T(1,1) ≈ 200 Hz / B1 ≈ 262 Hz | 小ぶりな OM / コンサートボディ（OM-28 / OM-18 系）。フィンガーピッキング・ソロギター向け。 |
| `steel_bright_pick` (`2`) | Steel Bright Pick | A0 ≈ 99 Hz / T(1,1) ≈ 195 Hz / B1 ≈ 254 Hz | ブリッジ寄りピッキングと明瞭な高域設定。16 ビートカッティング・ポップス伴奏向け。 |
| `nylon_classical` (`3`) | Nylon Classical Concert | A0 ≈ 92 Hz / T(1,1) ≈ 182 Hz / B1 ≈ 232 Hz | ファンブレーシング・シダー表板クラシックギター。低非調和性ナイロン弦（1〜3 弦プレーン、4〜6 弦巻弦）。 |

### 4.2 ファクトリプリセット（Program List ID `1`: 全 10 プリセット）

主要 4 モデルに加え、Dreadnought と Fingerstyle OM について **Rosewood / Mahogany × Phosphor Bronze / 80/20 Bronze の 2×2 全組み合わせ** をファクトリプリセットとして提供する。

| ID | Preset Key | 表示名 | `guitar_model` | `body_wood` | `string_material` | 想定用途 |
| :---: | --- | --- | --- | --- | --- | --- |
| `1` | `steel_dreadnought` | Steel Dreadnought | `steel_dreadnought` | `rosewood` | `phosphor_bronze` | 王道 D-28 系ストローク・弾き語り |
| `2` | `steel_fingerstyle` | Steel Fingerstyle OM | `steel_fingerstyle` | `rosewood` | `phosphor_bronze` | 艶やかな OM-28 系ソロ・アルペジオ |
| `3` | `steel_bright_pick` | Steel Bright Pick | `steel_bright_pick` | `rosewood` | `bronze_80_20` | 16 ビートポップス伴奏・カッティング |
| `4` | `nylon_classical` | Nylon Classical Concert | `nylon_classical` | `rosewood` | `phosphor_bronze`* | クラシック独奏・ボサノバ（ナイロン弦プロファイル） |
| `5` | `dreadnought_rosewood_bronze` | Dreadnought Rosewood + 80/20 Bronze | `steel_dreadnought` | `rosewood` | `bronze_80_20` | きらびやかなフォーク・ポップス伴奏 |
| `6` | `dreadnought_mahogany_phosphor` | Dreadnought Mahogany + Phosphor Bronze | `steel_dreadnought` | `mahogany` | `phosphor_bronze` | D-18 系、中域に芯のあるスタジオミックス向け伴奏 |
| `7` | `dreadnought_mahogany_bronze` | Dreadnought Mahogany + 80/20 Bronze | `steel_dreadnought` | `mahogany` | `bronze_80_20` | 乾いたパンチのフラットピッキング・ブルーグラス |
| `8` | `om_rosewood_bronze` | Fingerstyle OM Rosewood + 80/20 Bronze | `steel_fingerstyle` | `rosewood` | `bronze_80_20` | 抜けの良い煌びやかなフィンガースタイル |
| `9` | `om_mahogany_phosphor` | Fingerstyle OM Mahogany + Phosphor Bronze | `steel_fingerstyle` | `mahogany` | `phosphor_bronze` | OM-18 系、温かく歌う木質ソロギター |
| `10` | `om_mahogany_bronze` | Fingerstyle OM Mahogany + 80/20 Bronze | `steel_fingerstyle` | `mahogany` | `bronze_80_20` | 歯切れの良いブルース・ルーツ系指弾き |

\* `nylon_classical` は専用の低非調和性ナイロン弦物理プロファイル（1〜3 弦プレーン、4〜6 弦巻弦）を使用する。

---

## 5. チューニング・弦モード仕様

### 5.1 チューニングプリセット (`tuning_preset`, ID 4)

開放弦の基準 MIDI ノート番号（1 弦高音 → 6 弦低音）。`capo`（ID 5, `0..12`）設定時は全弦に `+capo` 半音が加算される。

| Index | Enum 値 | 1 弦 | 2 弦 | 3 弦 | 4 弦 | 5 弦 | 6 弦 |
| :---: | --- | :---: | :---: | :---: | :---: | :---: | :---: |
| `0` | `standard` | E4 (64) | B3 (59) | G3 (55) | D3 (50) | A2 (45) | E2 (40) |
| `1` | `drop_d` | E4 (64) | B3 (59) | G3 (55) | D3 (50) | A2 (45) | D2 (38) |
| `2` | `dadgad` | D4 (62) | A3 (57) | G3 (55) | D3 (50) | A2 (45) | D2 (38) |
| `3` | `open_g` | D4 (62) | B3 (59) | G3 (55) | D3 (50) | G2 (43) | D2 (38) |
| `4` | `open_d` | D4 (62) | A3 (57) | F#3 (54) | D3 (50) | A2 (45) | D2 (38) |

### 5.2 弦割り当てモード (`string_mode`, ID 3)

ノートイベントで `Guitar String`（`1..6`）が明示された場合はその物理弦を使用する。省略時は以下に従う。

- **`strict_6string` (`0`, デフォルト)**: 押弦可能な弦（$0 \le \text{fret} \le \max(24 - \text{capo},\, 1)$）からタプル `(busy, |fret - last_fret[s]|, fret, string_index)` の辞書順最小（非発音中優先 → 移動距離最小 → 低フレット優先 → 低番号弦優先）で決定論的に選択する。
- **`poly_fallback` (`1`)**: まず `strict_6string` と同様に空き弦を探し、押弦可能な弦がすべて発音中の場合は、現在非発音中の弦から開放音高が最も近い弦へ退避割り当てを行い、鍵盤／汎用 MIDI 和音入力時の不自然なボイススティールを抑制する。

---

## 6. パラメータ仕様（全 37 パラメータ）

コントロールモジュレーション最大クォンタムは `64` サンプル。`automation: sample_accurate` かつ `interpolation: linear` の項目はブロック内サンプル精度の線形ランプ補間に対応する。デフォルト値は [descriptor.json](../../metadata/descriptor.json)（正本）に基づく。

| ID | Path | 型 / 単位 | 範囲 | デフォルト | 補間 / オートメーション | 機能概要 |
| :---: | --- | --- | --- | :---: | --- | --- |
| 1 | `master_gain` | float (norm) | `0.0..1.0` | `0.72` | linear / sample_accurate | マスター出力ゲイン（80 Hz 平滑化あり） |
| 2 | `guitar_model` | enum | `0..3` | `steel_dreadnought` | step / none | 物理モデル＆専用 Body IR 切替 |
| 3 | `string_mode` | enum | `0..1` | `strict_6string` | step / none | 弦割り当てモード（`strict_6string` / `poly_fallback`） |
| 4 | `tuning_preset` | enum | `0..4` | `standard` | step / none | 6 弦チューニングプリセット |
| 5 | `capo` | int | `0..12` | `0` | step / none | カポタスト位置（半音） |
| 6 | `pick_position` | float (norm) | `0.05..0.50` | `0.20` | linear / sample_accurate | 弦長比でのピッキング位置（0.05=ブリッジ寄り、0.50=12F 中央） |
| 7 | `pick_hardness` | float (norm) | `0.0..1.0` | `0.58` | linear / sample_accurate | ピック硬さ（パルス幅・励振 LPF・コムノッチ深さに連動） |
| 8 | `pick_noise` | float (norm) | `0.0..1.0` | `0.36` | linear / sample_accurate | ピック／爪の弦擦過トランジェント量 |
| 9 | `finger_mix` | float (norm) | `0.0..1.0` | `0.0` | linear / sample_accurate | 指弾きブレンド（2 段階「指腹→爪」離弦・コム幅に連動） |
| 10 | `fret_buzz` | float (norm) | `0.0..1.0` | `0.22` | linear / sample_accurate | 強弾き大振幅時のフレット接触ビビり量 |
| 11 | `squeak_level` | float (norm) | `0.0..1.0` | `0.32` | linear / sample_accurate | 巻弦スライド・コードチェンジ離弦時の 2 フォルマント指擦れ音 |
| 12 | `string_damping` | float (norm) | `0.0..1.0` | `0.30` | linear / sample_accurate | 弦全体の減衰速度・高域損失 |
| 13 | `inharmonicity` | float (norm) | `0.0..1.0` | `0.42` | linear / sample_accurate | 弦剛性による倍音非調和性（ハイブリッド分散 APF 係数） |
| 14 | `palm_mute_depth` | float (norm) | `0.0..1.0` | `0.72` | linear / sample_accurate | パームミュート時の減衰・こもり深さ |
| 15 | `pitch_glide` | float (norm) | `0.0..1.0` | `0.38` | linear / sample_accurate | 強アタック直後の張力変動ピッチ沈み込み量 |
| 16 | `sympathetic_level` | float (norm) | `0.0..1.0` | `0.28` | linear / sample_accurate | ブリッジ経由の他弦共鳴レベル |
| 17 | `tuning_drift` | float (cent) | `0.0..15.0` | `1.8` | linear / sample_accurate | 発音ごとの微小音程ゆらぎ最大幅（cent） |
| 18 | `polarization_coupling` | float (norm) | `0.0..1.0` | `0.45` | linear / sample_accurate | 垂直 $y$ / 水平 $x$ 偏波間のエネルギー結合率 |
| 19 | `body_size` | float (norm) | `0.0..1.0` | `0.58` | step / none | ボディサイズ（IR 時間軸ワープ＋A0 / T(1,1) / B1 周波数移動） |
| 20 | `body_mix` | float (norm) | `0.0..1.0` | `0.78` | linear / sample_accurate | ダイレクトサドル音とボディ共鳴 IR のブレンド |
| 21 | `body_air_resonance` | float (norm) | `0.0..1.0` | `0.64` | linear / sample_accurate | Helmholtz A0 空気共鳴ピーキング（$\pm 4.2\,\text{dB}$）＆双方向帰還量 |
| 22 | `body_brightness` | float (norm) | `0.0..1.0` | `0.52` | linear / sample_accurate | $2.1\,\text{kHz}$ ハイシェルフによるボディ明度調整 |
| 23 | `stereo_width` | float (norm) | `0.0..1.0` | `0.56` | linear / sample_accurate | M/S ステレオ幅＋弦別空間パン幅＋ITD スパン＋ルーム広がり |
| 24 | `mic_blend` | float (norm) | `0.0..1.0` | `0.48` | linear / sample_accurate | デュアルマイク配分（0=サウンドホール近接、1=12F 側） |
| 25 | `vibrato_rate` | float (Hz) | `1.0..10.0` | `5.4` | linear / sample_accurate | ビブラート周期（Hz） |
| 26 | `vibrato_depth` | float (cent) | `0.0..80.0` | `22.0` | linear / sample_accurate | ビブラート最大深さ（cent） |
| 27 | `strum_speed` | float (norm) | `0.0..1.0` | `0.50` | linear / sample_accurate | ストローク掃引速度（0=58 ms、0.5=30 ms、1=13 ms @100 BPM） |
| 28 | `strum_tempo_sync` | float (norm) | `0.0..1.0` | `0.70` | linear / sample_accurate | テンポ（BPM）へのストローク速度追従度 |
| 29 | `strum_vel_speed` | float (norm) | `0.0..1.0` | `0.60` | linear / sample_accurate | ベロシティによる掃引速度＆ピッキング位置連動度 |
| 30 | `strum_curve` | float (norm) | `-1.0..1.0` | `0.25` | linear / sample_accurate | 手首の非線形加速カーブ（正=加速、負=減速） |
| 31 | `strum_up_strings` | int | `2..6` | `4` | step / none | アップストロークで主に弾く高音側弦本数 |
| 32 | `strum_humanize` | float (norm) | `0.0..1.0` | `0.35` | linear / sample_accurate | タイミング・ベロシティ・ピッキング位置の揺らぎ |
| 33 | `chord_change_gap` | float (norm) | `0.0..1.0` | `0.40` | linear / sample_accurate | コードチェンジ直前の左手離弦ミュートギャップ |
| 34 | `room_mix` | float (norm) | `0.0..1.0` | `0.35` | linear / sample_accurate | 拡散 ER ＋ 8ch Hadamard FDN ルーム残響ミックス（0=完全ドライ） |
| 35 | `room_size` | float (norm) | `0.0..1.0` | `0.45` | step / none | ルームサイズ（遅延長・RT60 $0.19\text{–}0.95\,\text{s}$・高域吸音） |
| 36 | `body_wood` | enum | `0..1` | `rosewood` | step / none | サイド＆バック材切替（`rosewood` / `mahogany` 専用 128 ms IR＋連成調整） |
| 37 | `string_material` | enum | `0..1` | `phosphor_bronze` | step / none | 巻弦素材切替（`phosphor_bronze` / `bronze_80_20`） |

---

## 7. イベント・アーティキュレーション・エクスプレッション仕様

### 7.1 アーティキュレーション（全 15 種）

| ID | Semantic ID | 名称 | 動作仕様 |
| :---: | --- | --- | --- |
| `1` | `normal` | Normal | 標準ピッキング／指弾き |
| `2` | `hammer` | Hammer-On | 発音中弦のレガート上行（旧波形の均一減衰 `0.22x`＋$C^1$ クロスフェードで基音相殺を防止、フレット打撃タップ付加） |
| `3` | `pull` | Pull-Off | 発音中弦のレガート下行（左手弾き出し励振） |
| `4` | `slide` | Slide | $52\,\text{ms}$ 連続スライド（$C^\infty$ フレット通過ディテント $\alpha=0.54$、フレット通過タップ・$1.4\,\text{ms}$ 微小減衰・巻弦摩擦音あり） |
| `5` | `gliss` | Glissando | $85\,\text{ms}$ 広域グリッサンド（軽めのフレットディテント $\alpha=0.36$ ＋摩擦音） |
| `6` | `bend` | Bend | `Pitch Bend` エクスプレッション連動のチョーキング（張力増に伴う明度上昇あり） |
| `7` | `vibrato` | Vibrato | 初期ビブラート深さ `0.75` 付き発音 |
| `8` | `mute` | Mute | $5\,\text{ms}$ の $C^1$ Raised Cosine 高速ハードミュート＋ボディタッチ音 |
| `9` | `palm_mute` | Palm Mute | 強いブリッジ側ダンピング（$T_{60} \times (1 + 14\, p_{\text{pm}})^{-1}$）＋低域パンチ維持＋ボディタップ |
| `10` | `harmonic` | Harmonic | ナチュラル／人工ハーモニクス（対応ノード: `12F`=2 倍音, `7F/19F`=3 倍音, `5F`=4 倍音, `4F/9F`=5 倍音, `3F`=6 倍音、自動 Let Ring） |
| `11` | `dead_note` | Dead Note | 短減衰（$T_{60,y}=36\,\text{ms}, T_{60,x}=44\,\text{ms}$）のパーカッシブなミュート音 |
| `12` | `vendor:net.puchinya.guitar-phys:brush` | Brush | コードブラッシング音（短減衰＋帯域制限された擦過音＋ボディタップ） |
| `13` | `vendor:net.puchinya.guitar-phys:let_ring` | Let Ring | `NoteOff` 後も自然減衰を維持 |
| `14` | `staccato` | Staccato | $65\,\text{ms}$ 経過後に自動ダンピング（$T_{60,y} \le 55\,\text{ms}$）へ移行 |
| `15` | `accent` | Accent | ベロシティ `1.22x` ブースト（上限 `1.15`） |

### 7.2 ノートエクスプレッション ＆ コントローラ

| 種別 | ID | 名称 | 範囲 / 値 | 仕様 |
| --- | :---: | --- | --- | --- |
| Numeric Expr | `1` | Pitch Bend | `-24.0..+24.0` semitone | 発音中ノートの連続ベンド（約 $1.4\,\text{ms}$ 平滑化） |
| Numeric Expr | `2` | Pressure | `0.0..1.0` | 発音中ノートの追加ダンピング／ミュート圧力 |
| Numeric Expr | `3` | Timbre (Pick Pos) | `0.0..1.0` | 後続アタックのピッキング位置上書き（`0.05..0.50`） |
| Numeric Expr | `6` | Brightness | `0.0..1.0` | 発音中ノートの高域減衰バランス調整 |
| Numeric Expr | `7` | Vibrato Depth | `0.0..1.0` | 発音中ノートのビブラート深さ（約 $25\,\text{ms}$ 平滑化） |
| One-shot Int | `0x10001` | Guitar String | `1..6`（`0`=自動） | 発音する物理弦の明示指定 |
| One-shot Int | `0x10002` | Guitar Fret | `0..24`（`-1`=自動） | 押弦フレットの明示指定 |
| One-shot Int | `0x10003` | Pick Direction | `0`=Auto, `1`=Down, `2`=Up, `3`=Finger, `4`=Thumb | ピッキング方向・奏法指定 |
| One-shot Int | `0x10004` | Harmonic Node | `0..19` | ハーモニクス節フレット指定 |
| Controller | `1` | `guitar.palm_mute` | `0.0..1.0` | リアルタイム・パームミュート深さ |
| Controller | `2` | `guitar.let_ring` | `0.0..1.0` (`>=0.5` ON) | サステイン維持（ペダル相当） |
| Controller | `3` | `guitar.damper` | `0.0..1.0` (立上り `>=0.5`) | 全弦一括ハードミュート（$12\,\text{ms}$） |
| Controller | `4` | `guitar.pick_position` | `0.0..1.0` | ピッキング位置オーバーライド（`0.05..0.50`） |

---

## 8. 音響品質・自動検証基準

すべての変更は以下の 3 つの自動検証ゲートを通過することを仕様上の受入条件とする。

1. **Rust ユニット＆音響回帰テスト**（`cargo test -p soraoto-plugin-abi -p guitar-phys-core`、全 **33** テスト: `guitar-phys-core` 30 件 + `soraoto-plugin-abi` 3 件）:
   - ビット決定性・ブロックサイズ不変性（`1` vs `37` vs `128` サンプル完全一致）
   - 全弦・高フレット音程精度（誤差 $< 12\,\text{cents}$）
   - ベロシティと RMS・高域比率の単調増加性
   - 6 弦強奏・再ピッキング・NoteOff・ビブラート切替・ナイロンダンパーでのクリック／チャタリング禁止
   - プルオフ基音維持（$H_1 > 1.2 H_2$）＆休符 $300\,\text{ms}$ 後の残留ノイズ $< 1.5 \times 10^{-4}$
   - 高フレット保持音の偏波うねり爆発禁止（$25\,\text{ms}$ RMS 窓の最小値からの再上昇 $< +1.5\,\text{dB}$）
   - 8ch FDN ルームテイルの高域バズ禁止
   - Package A〜G 機能検証（fret buzz、弦別ステレオ、ハーモニクス節、release velocity、room_mix、マルチサンプルレート `44.1 / 48 / 96 kHz`、poly_fallback、128 ms IR、2 段階指腹→爪、ファントム倍音、双方向 A0/T(1,1)、デュアルマイク ITD、2 フォルマント squeak、Rosewood/Mahogany 専用 IR 減衰差、Phosphor/80-20 Bronze 差）

2. **WASM ABI 1.0 適合テスト**（`node tests/wasm/abi-conformance.test.mjs`）:
   - 0 ホストインポート、14 ABI エクスポート（+ `memory`）、`soraoto.plugin.v1` / `soraoto.interface` カスタムセクション一致、全 **10** ファクトリプリセット発音確認、ビット決定性確認。

3. **9 カテゴリ WAV 自動ノイズ監査**（`python3 tools/analyze_samples.py --check`）:

   | # | 監査項目 | 合格基準 |
   | :-: | --- | --- |
   | 1 | ハードクリップ（$|x| \ge 0.995$） | `0` サンプル |
   | 2 | ソフトシーリング飽和（$|x| > 0.85$） | `0` サンプル（`sat85 == 0`） |
   | 3 | DC オフセット（$|\bar{x}|$） | `<= 0.001` |
   | 4 | サブソニックランブル（$< 35\,\text{Hz}$ / RMS） | `<= -20.0 dB` |
   | 5 | 超高域／エイリアシング（$> 10\,\text{kHz}$ / RMS） | `<= -26.0 dB` |
   | 6 | アタック＆Side 鋭利クリック（`d3`） | L/R `<= 0.085`、Side `<= 0.075` |
   | 7 | サステイン中クリック（`sus_d3` / クレスト比） | `sus_d3 <= 0.045`、`crest <= 11.5` |
   | 8 | 局所高域バズ／ビビりバースト（$> 3\,\text{kHz}$ HP） | ピーク `<= 0.24`、サステイン比 `<= 0.42` |
   | 9 | 定常サステイン高域バズ（`d2/RMS`）・位相相関・テイル底 | 中央値 `<= 0.055`、p95 `<= 0.085`、L/R 相関 `>= 0.20`、末尾 0.4 s `<= -42.0 dB` |
