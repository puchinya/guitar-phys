# GuitarPhys 音源設計書（物理モデリング・DSP アーキテクチャ）

本書は `GuitarPhys` の内部構成、物理モデリング数理設計、ゼロレイテンシ畳み込み、メタデータ生成パイプライン、および WASM リアルタイム実行最適化の設計を記述する。

---

## 1. ワークスペース構成と責務分離

```text
crates/
├── soraoto-plugin-abi/   # #![no_std] ABI 1.0 repr(C) 構造体、決定論的 CBOR コーデック、LIFO 固定アリーナ
├── guitar-phys-core/     # #![no_std] ABI 非依存の 6 弦物理ギター DSP エンジン (GuitarEngine)
├── guitar-phys-wasm/     # ゼロインポート Core Wasm cdylib (14 個の soraoto_plugin_* エクスポート)
└── guitar-phys-cli/      # ネイティブ 48 kHz 16-bit ステレオ WAV レンダラ & .guitardsl デュオ再生
metadata/                 # 仕様正本 (descriptor.json, interface.soraoto, presets.json)
tools/                    # コード生成 (generate_metadata.py, generate_body_irs.py), セクション埋込, ノイズ監査
tests/wasm/               # Node.js WASM ABI 1.0 適合・決定性テスト
```

- **`guitar-phys-core` は ABI に一切依存しない**：イベントは純粋な Rust Enum（`GuitarEvent`）で受け取り、WASM プラグインとネイティブ CLI・将来の `SuperSynth` の両方から同一 DSP を直接駆動できる。
- **完全 `#![no_std]`・ヒープ確保ゼロ**：すべての遅延線・FFT バッファ・パラメータ配列を固定長配列で静的に保持し、音声スレッド上の動的メモリ確保を排除している。

---

## 2. 全体 DSP シグナルフロー

```mermaid
flowchart LR
    EV["GuitarEvent / StrumPlan"] --> ALLOC["StringAllocator (strict_6string / poly_fallback)"]
    ALLOC --> STR["6x PhysicalString (Dual-Polarization Waveguide y/x)"]
    STR -->|"bf[s] (Bridge Force)"| SYMP["Cross-String Bus (950 Hz LPF) + Bidirectional A0 / T(1,1) Body Resonators"]
    SYMP -->|"symp_drive[s] + body_mode_fb"| STR
    STR -->|"sum(bf), tilt(bf * pan), sum(tap)"| CONV["BodyConvolver (6144-tap Stereo Body IR)"]
    CONV -->|"Part 0: SIMD128 FIR + Part 1..47: 256-pt Overlap-Save FFT"| TONE["Dual-Mic Proximity + >260Hz ITD + M/S Width + A0 Peaking + 2.1kHz Shelf"]
    TONE --> FDN["3-Stage Diffuser + Comb-Free Booth ER + Modulated 8ch Hadamard FDN"]
    FDN --> DC["18 Hz SR-Calibrated DC Blocker"]
    DC --> OPT["Stereo-Linked True-RMS Optical Leveler (28ms RMS, DAW-Calibrated)"]
    OPT --> CEIL["Transparent Peak Limiter (0.63) + C1 Soft Ceiling (0.82..0.96)"]
    CEIL --> OUT["Stereo Output (L, R)"]
```

---

## 3. 物理弦モデル設計 (`crates/guitar-phys-core/src/string_wg.rs`)

各物理弦（`PhysicalString` × 6）は、表板に垂直な振動（**y 偏波**: 強い初期アタックと速い減衰）と表板に平行な振動（**x 偏波**: 長いサステイン）の **デュアル偏波デジタルウェーブガイド** で構成される。

### 3.1 ループ構成と音程補償

- **リングバッファ**: `WG_BUF_LEN = 4096`（96 kHz で低音 D2 = 73.4 Hz ≈ 1308 サンプルまで余裕をもって収容）。
- **分数遅延**: 4 点 3 次ラグランジュ補間（`read_lagrange3`）。
- **3 帯域周波数選択的ループ損失（2 段 LPF ＋ 対称 3 タップ $f^2$ 内部摩擦 FIR）**: 広帯域放射損失 `g_smooth` と 2 段 1 次 LPF（中域 500 Hz–2.5 kHz の歌うサステインを保持）に加え、厳密 1.0 サンプル直線位相の対称 3 タップ FIR（$\alpha + (1-2\alpha)z^{-1} + \alpha z^{-2}$）で物理的な $f^2$ 内部摩擦を再現し、超高域をシルクのように自然減衰させる。開放弦（ボーンナット: `0.94`）と押弦（金属フレット＋指先肉吸収: `1.03..1.18`）の減衰差も再現する。
- **ハイブリッド 1 次×2 段＋2 次バイカッド分散オールパスフィルタ**: 弦剛性による倍音非調和ストレッチ $f_n = n f_0 \sqrt{1 + B n^2}$ を低域極（~480 Hz）の 2 次 APF と 1 次 APF×2 段で高精度に再現。フレット短縮則 $B \propto 1/L^2$ に基づき `fret_stiff = clamp(2^(fret / 7.5), 1.0, 3.2)` で高フレットの剛性感をスケールする。
- **サブセント音程補償**: 2 段 LPF の位相遅延 $\tau_{\text{lp}} = \frac{2 h}{1 - h}$、対称 3 タップ FIR の厳密遅延 `1.0`、および基音角周波数 $\omega_0$ における 1 次/2 次分散 APF の厳密位相遅延 $\tau_{\text{disp}}(\omega_0)$（`atan_f32` 使用・キャッシュ済）を総遅延 $D = f_s / f_0 - \tau_{\text{lp}} - \tau_{\text{disp}}$ から正確に差し引く。
- **帯域制限ファントム倍音（縦振動・張力変調フォース）**: 横振動エネルギー代理量 $y^2 + 0.65 x^2$ を 680 Hz HPF → 3.2 kHz LPF の 2 極帯域制限フィルタへ通してブリッジフォースへ注入。DC や低域の濁り・高域エイリアシングを防ぎつつ、強奏時の巻弦特有の唸りと倍音和差の厚みを自然に付加する。
- **リップルフリー張力ピッチグライド**: 振幅エンベロープを 2 段カスケード 6.5 Hz LPF（24 ms × 24 ms）で平滑化し、$2 f_0$ リップルによる遅延変調 FM バズを完全に排除しつつ強弾き時の自然な音程沈み込みを実現する。
- **ピッチ正規化偏波結合**: $y/x$ 間のエネルギー保存回転角を $\theta = \mathrm{clamp}(\omega_{\text{pol}} / f_0, 0, 0.008)$ とピッチ反比例で正規化し、高フレット保持音で高速位相打ち消し（うねり爆発）が起きないよう制御する。

### 3.2 モード選択的・双方向ボディ連成（A0 / T(1,1) / B1）

弦の基音 $f_0$ または第 2 倍音 $2 f_0$ がボディの主共鳴周波数 $f_m \in \{A_0, T(1,1), B_1\}$（`body_size` でスケール済み）に近接するとき、ローレンツ型結合係数（$Q \approx 8$）により `t60_y` 短縮と `bridge_admittance` 増加を行うのに加え、`GuitarEngine` のブリッジバス上に **Helmholtz A0（$Q=7$）およびトップ板 T(1,1)（$Q=9$）の 2 極ユニティピーク共振器** を配置。総ブリッジ力から励起された共振出力をパッシブ符号（負帰還インピーダンス負荷・振幅境界付き）で各弦へ微弱帰還し、発振リスクゼロのまま特定音高でのアタック直後の「胴が吸い込んで膨らむ（bloom）」挙動と自然な低域木胴共鳴を再現する。

### 3.3 励振（ピッキング・指弾き・再ストローク・ノイズ）設計

- **スリップ・リリース速度パルス＋2 段階「指腹 → 爪」離弦モデル**: 前半 84% をエルミート曲線（$u^2(3-2u)$）で張力蓄積し後半 16% で急速に離弦する非対称パルス（ゲージ・ベロシティ・人間的ジッタでスケーリング＋面積正規化）。指弾き（`finger_mix` / `Finger` / `Thumb`）では指腹の押し込み開始から `0.32–0.78 ms` 遅延させて $C^1$ 滑らか・専用 LPF 帯域制限付きの爪エッジ離弦パルス（ステージ 2）を重ね、木の基音と爪の輪郭の立体感を再現する。
- **動的ピッキング位置コムフィルタ**: $e_{\text{comb}}[n] = e[n] - \alpha_{\text{comb}} e[n - \beta D]$。接触幅が狭いハードピックほど深く（`0.93`）、幅広の指の腹ほど浅く（`0.68`）、ハーモニクスでは開放的（`0.58`）に動的制御する。
- **ゼロクリック再ピッキング（`repluck_damp`）**:
  - 同一フレット再ストローク時は、ディレイライン内に矩形ノッチを作らないよう `damp_waveguide_uniform(0.46)` で全アクティブ長を均一減衰させ、減衰差分を `xfade_tail` へ逃がして段差クリックをゼロ化する。同時に `repluck_damp_samples`（0.6〜2.4 ms）の間だけ Hann 窓付きピック接触ブラシ音を鳴らしてから新パルスを発射する。
  - フレット変更時は `xfade_tail += prev_bridge_out` の後にウェーブガイドをクリアし、旧音高の残留ゴーストを断つ。
- **フレットビビり（`fret_buzz`）**: 垂直変位 `-next_y` がクリアランス閾値を超えたときのみ $C^1$ 連続な 2 次立ち上がり（`excess^2`）でエンベロープを駆動し、2.3〜3.2 kHz 共振バンドパスフィルタ経由で金属接触バーストを生成する。
- **帯域制限ピック／Brush 接触音**: 立ち上がりランプ（16 サンプル）と 2.1 kHz LPF（`exc_noise_lp_state` / `exc_air_lp_state`）を通し、raw ホワイトノイズ由来の `d3` スパイクを防止する。

### 3.4 奏法（Slide / Hammer / Pull / Harmonic / Release）設計

- **Slide / Gliss**: 内部線形ピッチ $p$ に $C^\infty$ フレット・ディテント $g(p) = p - \frac{\alpha}{2\pi}\sin(2\pi p)$ を適用し、整数フレット付近でわずかに滞留・フレット間で素早く移動するフレット付きギター特有の挙動を実現。整数フレット通過ごとにボディタップ、1.4 ms の微小高域吸収、巻弦摩擦音を付加する。
- **Hammer / Pull**: 旧音高の定在波を `damp_waveguide_uniform(0.22)`＋`xfade_tail` で抑えることで、遅延長切替時の基音逆位相キャンセル（オクターブ上がりのキンキン音）を防止する。
- **Harmonic**: ノード（12F/7F/19F/5F/4F/9F/3F）に応じた純正倍音シフトに加え、倍音自身の基音周期 $f_s / f_{\text{harm}}$ での正帰還強化コムと低めの高域損失、指離れタッチ音で透明なベル響きを作る。
- **ダウン／アップストローク極性・接触幅の非対称化**: `PickDirection::Up` では初期弦変位の極性反転（`exc_polarity = -1.0`）に加え、やや狭い接触幅（パルス幅 `0.89x`、LPF `1.06x`、コム深さ `+0.02`）を与え、ダウンの押し込み感とアップの軽やかなキレの差を物理的に再現する。
- **スイープ 2 フォルマント巻線指擦れ（`squeak`）**: スライド・ポジション移動・リリース時の巻線摩擦を、スライド方向・速度に応じて 2 本の共振ピーク（~2.3 kHz と ~3.7 kHz）が 2 次コサインテイラー近似（毎サンプル三角関数ゼロ）で滑らかにスイープする 2 フォルマント共振器で生成する。
- **Release ＆ コードチェンジ微弱開放タッチ音**: `release_velocity` に応じて減衰時定数（~42〜82 ms）を連続制御し、押弦中のリリース（コードチェンジ離弦）時には、開放弦ピッチを帯びた $C^1$ 滑らか raised-cosine 微弱開放パフ（~880 Hz LPF、14 ms）と極小フレット離弦タップを加え、クリックゼロのまま左手の人間味を付加する。

---

## 4. ブリッジ連成・ステレオ Body IR コンボルバ設計 (`body_convolver.rs`)

### 4.1 弦間共鳴と弦別空間放射

- **自己フィードバック除外型ブリッジ共鳴**: 各弦の出力 `bf[s]` を 950 Hz LPF で平滑化し、`total_lp - last_string_lp[s]` のみを弦 `s` へ戻すことで自己発振を物理的に遮断。無音開放弦が休符後に不協和なドローンを残さないよう、アイドル開放弦には短めの減衰上限（`t60 <= 0.28s`）を設けている。
- **弦別空間チルト**: 1 弦（`+1.0`）〜 6 弦（`-1.0`）の重み付き和 `bridge_tilt` を `BodyConvolver::process_sample_stereo` へ渡し、ダイレクトサドル成分とボディ M/S 出力へ微細な L/R バイアスを付与する。FFT 計算量を増やさずにアルペジオの立体分離とストロークの左右掃引感を実現している。

### 4.2 ゼロレイテンシ 6144-tap 分割畳み込み

- **Partition 0（taps `0..128`）**: 2 倍長リングバッファ上で時間領域ドット積を毎サンプル実行（WASM では `f32x4` `simd128` 命令で 32 FMA/ch）→ **レイテンシ 0 サンプル**。
- **Partitions 1..47（taps `128..6144`, 128.0 ms @ 48 kHz）**: 128 サンプル蓄積ごとに 256 点 Radix-2 FFT による Overlap-Save 畳み込みを実行し、周波数遅延線（FDL）で 47 パーティションを複素積和する。A0 / T(1,1) 低域胴鳴りの余韻を途中で切らずに再現し、ブロック境界に依存せず **任意のホストブロック長でビット完全一致** する。
- **帯域制限リサンプリング＆`body_size` 時間軸ワープ**: 48 kHz 以外のサンプルレートや `body_size != 0.56` の場合、8-tap Hann 窓付き帯域制限 sinc 補間（ダウンサンプリング時カットオフ $f_c = 0.96 / \text{ratio}$）でエイリアシングなしに IR を再パーティション化する。

### 4.3 周波数依存デュアルマイク・拡散後 ER・8ch FDN ルーム・ジッパー対策

- **周波数依存デュアルマイク収音モデル**: サウンドホール側マイク（L）に `mic_blend` 連動の **185 Hz 近接効果ローシェルフ** を備え、さらに `260 Hz` クロスオーバーより上の中高域成分のみに `0.12–0.34 ms` の **周波数依存 ITD** を適用。低域（`< 260 Hz`）のモノラル位相整合を完全に保ちつつ、実録ステレオマイキングの奥行きを再現する。
- **サイド＆バック材選択（`body_wood`, ID 36: `rosewood` / `mahogany`）**: 全 4 モデルに対し **Rosewood 専用 6144-tap IR と Mahogany 専用 6144-tap IR（計 8 本）** を物理合成・静的内蔵し、`body_wood` に応じて IR ごと切り替える（リアルタイム CPU 負荷増加ゼロ）。`Mahogany` IR は軽い背板による高めの A0/B1（+3.2% / +5.5%）・引き締まった低域 Q（`0.78x`）・密で速い 350–1200 Hz 木質中域モード・2 kHz 以上の高速高域内部減衰（低 Q＋1120 Hz テール吸音）を時間領域から再現し、さらに `GuitarEngine` 側の弦間／ボディ共鳴結合もタイト化（`0.84x` / `0.88x`）して D-18 / OM-18 系の乾いた芯のある鳴りを実現する。
- **弦素材選択（`string_material`, ID 37: `phosphor_bronze` / `bronze_80_20`）**: 巻弦係数 `wound_factor` で重み付けし、`80/20 Bronze` では巻弦の励振 LPF（+18%）・パルス幅（-8%）・ピック/爪輪郭・高域倍音サステイン（LPF 損失 -16%）・分散剛性（+10%）・ファントム倍音（+18%）・巻線指擦れフォルマント（+7%）を真鍮系巻線特性へ変化させる。ファクトリープリセットとして Dreadnought / OM それぞれの 2×2 組み合わせ（計 10 プリセット）を同梱する。
- **軽量パラメータ分離**: `body_mix`, `body_brightness`, `stereo_width`, `mic_blend`, `room_mix` の変更時は `set_fast_params()` のみを呼び、IR や FDN の再計算を回避しつつ 45 Hz（~3.5 ms）1 次 LPF で毎サンプル平滑化してオートメーション時のジッパーノイズを排除する。
- **3 段 Schroeder ディフューザ＋コムレス拡散後 ER＋変調 8ch Hadamard FDN**: 3.1 / 5.4 / 7.9 ms の全通過ディフューザ通過後の信号を ~2.2 kHz LPF で柔らかくした非対称ブース初期反射タップ（6.8〜23 ms、コム感ゼロ）と、0.19〜0.53 Hz の 8 相正弦波変調付き **8×8 直交 Walsh-Hadamard FDN**（WASM `simd128` 2×`f32x4` バタフライ）により、高密度で温かみのある木質スタジオ残響を生成する。`room_size` が遅延長・RT60（0.19〜0.95 s）・高域吸音を連動制御し、`room_mix` がウェット量を独立制御する。

---

## 5. 出力ダイナミクス・DAW ラウドネス整合設計 (`lib.rs`, `metadata/presets.json`)

- **モデル間ラウドネス整合**: `metadata/presets.json` 上で 4 モデル（Dreadnought / Fingerstyle OM / Bright Pick / Nylon Classical）の `body_drive_gain`・`direct_feed_gain`・`relative_gain` を整合し、DAW 上のプリセット切替時の音量段差を解消している。
- **ステレオリンク True-RMS オプティカルレベラー**: 28 ms の二乗平均積分（`rms_sq_env`、閾値 `0.095` ≈ `-20.4 dBFS`）により低音弦の基本波周期リップルと相互変調歪みを完全に防ぎつつ、18 ms アタック / 220 ms リリースで強奏コードのみを穏やかにまとめ、DAW 音源として即戦力のラウドネスレンジと生楽器の広いダイナミクスを両立する。
- **透明ピークリミッタ (`0.63`) ＋ 広域 C1 ソフトシーリング (`0.82..0.96`)**: 0.12 ms アタック / 180 ms リリースのピークレベル制御と $\tanh$ 緊急保護により、強奏ストロークでも `sat85 = 0`（フラットトップ飽和ゼロ）を維持する。CLI の 16-bit WAV 書き出しでは決定論的 TPDF ディザ（±1 LSB）を適用する。

---

## 6. メタデータ＆最小位相 Body IR 生成パイプライン (`tools/`)

```mermaid
flowchart TD
    M1["metadata/descriptor.json"] --> GEN["tools/generate_metadata.py"]
    M2["metadata/presets.json"] --> GEN
    GEN --> CBOR["target/generated/guitar-phys_descriptor.cbor"]
    GEN --> PROF["crates/guitar-phys-core/src/generated_profiles.rs"]
    GEN --> DESC["crates/guitar-phys-wasm/src/generated_descriptor.rs"]
    GEN --> IRGEN["tools/generate_body_irs.py"]
    IRGEN --> IRS["crates/guitar-phys-core/src/generated_body_irs.rs"]
    CBOR --> EMB["tools/append_custom_sections.py"]
    IFACE["metadata/interface.soraoto"] --> EMB
    WASM["target/.../guitar_phys_wasm.wasm"] --> EMB
    EMB --> DIST["dist/guitar-phys.wasm"]
```

- **因果最小位相 6144-tap Body IR 合成** (`tools/generate_body_irs.py`):
  1. 低域の結合空洞・表板モード（8〜9 モード: A0, T(1,1), B1, 双極子等）と高密度スプルース／シダー板モード場（760 Hz〜11.4 kHz, 約 390 モード、ブレーシングクラスタ変調・対数正規 Q 分布・曲げ波分散・左右デュアルマイク放射極性付き）を 128 ms 窓へ重畳。
  2. 5.2 ms 以降を滑らかに 1.42 kHz LPF へブレンドし、10〜25 ms の木質中域鳴りを保ちつつ高域の粒状テイル残響を抑制。
  3. 目標ボディ伝達関数との広域平滑補正比に対し **8192 点ゼロパディング Real Cepstrum（実ケプストラム）因果最小位相リフタ** を適用し、循環折り返しとゼロ位相プリリンギングを完全に排除。
  4. 100 Hz〜5.5 kHz の 1/3 オクターブ平均エネルギーで正規化し、ピーク正規化 `i16` 配列（6144 サンプル）として Rust コードへ静的に埋め込む。

---

## 7. サンプルレート非依存性・WASM `simd128` 実行性能設計

- **分岐なし WASM `simd128` 数学近似 (`math::simd`)**: `#![no_std]`・外部クレートゼロのまま `core::arch::wasm32` で 4 並列の `sin_f32x4` / `cos_f32x4`（`f32x4_nearest` レンジリダクション＋ビットマスク象限折り返し＋7 次ミニマックス多項式）、`exp2_f32x4` / `exp_f32x4`（`f32x4_floor`＋6 次ミニマックス多項式）、3 命令 `sanitize_f32x4`、2 命令 `clamp_f32x4` を実装。スカラー `clamp` / `sanitize` / `abs_f32` も分岐なしの `select` / ビット演算へ最適化している。
- **`BodyConvolver` の全面 `simd128` 化**:
  - **Partition 0 FIR (`dot128_stereo`)**: `v128_load` による 2x アンロール連続ベクトル積和＋2 段シャッフル水平加算。
  - **FDL 複素積和（47 パーティション × 129 ビン × L/R）**: 4 ビン同時 `f32x4` 複素積和および IFFT テイル出力の `sanitize_f32x4` 書き出し。
  - **256 点 Radix-2 FFT (`fft256`)**: ステージ別連続ツイストルテーブル（`tw_stage_cos` / `tw_stage_sin`）を用い、`len = 8..=256` の全 6 ステージを 4 バタフライ同時 `f32x4` 化。
  - **8ch Hadamard FDN＋L/R フィルタ群**: 8 チャネルを 2 グループ×4 レーンの `f32x4` で位相更新・`sin_f32x4` 変調 LFO・線形補間・木質吸音 LPF・8×8 直交 Walsh-Hadamard バタフライ演算し、Air Biquad・High-Shelf・3 段ディフューザ・DC ブロッカも L/R ペア SIMD 化。
- **`PhysicalString` ホットパスの SIMD 化・キャッシュ**:
  - **6 弦バッチ `sin_f32x4` ビブラート**: `GuitarEngine::process_block` で 6 弦のビブラート LFO を `sin_f32x4` で一括計算し、全弦ビブラート時の追加負荷を実質ゼロ化。
  - **単一 `v128_load` 3 次ラグランジュ補間**: 遅延リング末尾に 4 サンプルのミラー領域（`WG_BUF_LEN + 4`）を設け、`read_lagrange3_dual` で y/x 2 偏波の `f32x4_floor` と連続 4 点 `v128_load` 補間を実行。2 段 LPF＋3 段分散 APF も y/x ペア SIMD 化。
  - **係数の事前計算＆キャッシュ**: `PhysicalString::prepare`・`GuitarEngine::prepare`・`BodyConvolver::configure` での定数事前計算に加え、フレット剛性・squeak/buzz 共振器係数をキャッシュし、定常サステイン中の同一ピッチ・同一減衰パラメータ区間では周波数・ボディ連成・減衰係数をブロック長非依存のまま再利用して毎サンプルの超越関数・除算を削減している。
- **セグメント一括処理**: `guitar-phys-wasm` の `soraoto_plugin_process` と `guitar-phys-cli` の `Timeline::render` は、アクティブな線形パラメータランプがない区間では次のイベント／パラメータ変更点までをまとめて `process_block(&mut out_l[i..seg_end], ...)` へ渡す。サンプル精度・ビット決定性を 100% 維持しつつブロック処理オーバーヘッドを最小化する。
- **対数パラメータスケール**: `math::ln_f32` / `exp_f32` を用いて WASM 側 `norm_to_plain` で `log` スケールパラメータを `#![no_std]` 環境下で正確に展開する。
- **メモリ・スタック設計**: WASM 側は 1 MiB の LIFO 固定アリーナ（`FixedArena`）をホスト通信・入出力バッファ専用に提供し、`BodyConvolver` の 8ch FDN バッファ（`2560 × 8`）・拡散 ER バッファ（`2048 × 2`）およびディフューザ長は 48 kHz での最大 `room_size=1.0` と 96 kHz 動作の両立・省メモリ化のバランスで設計している。
