# GuitarPhys 実装・最適化設計書

本書は `GuitarPhys` のクレート設計、`#![no_std]` 固定メモリ構成、WASM ABI 1.0 ランタイム制御、`simd128` 最適化、インクリメンタルキャッシュ戦略、およびメタデータ／Body IR 生成パイプラインの実装設計を記述する。

> 物理モデルのアーキテクチャ図・数理方程式は [物理モデル・数理仕様書](../specs/physical-model-spec.md) を、ABI・全 37 パラメータ（Enum 識別子含む）・10 プリセット・検証基準は [音源仕様書](../specs/audio-engine-spec.md) を参照。

---

## 1. ワークスペース構成と責務分離

```mermaid
flowchart TD
    META["metadata/\n(descriptor.json, presets.json, interface.soraoto)"] --> GEN["tools/generate_metadata.py\ntools/generate_body_irs.py"]
    GEN --> CORE["crates/guitar-phys-core\n(#![no_std], ABI 非依存 DSP エンジン)"]
    GEN --> WASM["crates/guitar-phys-wasm\n(#![no_std] cdylib, 0 imports)"]
    ABI["crates/soraoto-plugin-abi\n(#![no_std] repr(C) ABI 1.0, CBOR, LIFO Arena)"] --> WASM
    CORE --> WASM
    CORE --> CLI["crates/guitar-phys-cli\n(48 kHz WAV & .guitardsl レンダラ)"]
    WASM --> DIST["dist/guitar-phys.wasm\n(+ soraoto.plugin.v1 / soraoto.interface)"]
```

| クレート / ディレクトリ | 環境 | 責務 |
| --- | --- | --- |
| `crates/soraoto-plugin-abi` | `#![no_std]` | ABI 1.0 `repr(C)` 構造体、決定論的 CBOR コーデック、LIFO 固定アリーナ（`FixedArena`） |
| `crates/guitar-phys-core` | `#![no_std]` | ABI 非依存の 6 弦物理ギター DSP（`GuitarEngine`, `PhysicalString`, `BodyConvolver`, `StringAllocator`, `strum`, `math`） |
| `crates/guitar-phys-wasm` | `#![no_std]` `cdylib` | ゼロインポート Core Wasm プラグイン。14 個の `soraoto_plugin_*` エクスポートと 1 MiB 固定アリーナを提供 |
| `crates/guitar-phys-cli` | `std` | ネイティブ 48 kHz 16-bit（TPDF ディザ付き）ステレオ WAV レンダラ＆`.guitardsl` デュオ再生 |
| `tools/` | Python 3 | メタデータ・CBOR・Rust プロファイル生成、8 本の 6144-tap Body IR 合成、WASM セクション埋込、9 カテゴリ WAV 監査 |
| `tests/wasm/` | Node.js | WASM ABI 1.0 適合性・カスタムセクション一致・全 10 プリセット発音・ビット決定性テスト |

- **`guitar-phys-core` の完全 ABI 非依存性**: 入力イベントは純粋な Rust Enum（`GuitarEvent`）で抽象化されており、WASM プラグイン・ネイティブ CLI・将来の `SuperSynth` のすべてが同一のビット決定論的 DSP を駆動できる。
- **完全 `#![no_std]`・ヒープ確保ゼロ**: 遅延線・FFT バッファ・周波数遅延線・FDN・パラメータ配列はすべて固定長配列として静的確保され、オーディオコールバック上の動的メモリ確保（`alloc`）は一切存在しない。

---

## 2. WASM ABI 1.0 ランタイム＆メモリ設計 (`guitar-phys-wasm`)

### 2.1 プラグインライフサイクル状態遷移

```mermaid
stateDiagram-v2
    [*] --> Created
    Created --> Initialized : soraoto_plugin_init(0x00010000)
    Initialized --> Configured : control(CONFIGURE: sample_rate, max_frames)
    Configured --> Active : soraoto_plugin_activate()
    Active --> Processing : soraoto_plugin_start_processing()
    Processing --> Active : soraoto_plugin_stop_processing()
    Active --> Configured : soraoto_plugin_deactivate()
    Configured --> Configured : control(CONFIGURE / LOAD_FACTORY_PRESET / LOAD_PROGRAM)
    Active --> Active : soraoto_plugin_reset(seed)
    Processing --> Processing : soraoto_plugin_process(block)
    Initialized --> Created : soraoto_plugin_terminate()
```

### 2.2 静的メモリレイアウトと LIFO アリーナ

- **`ARENA` (`FixedArena<1 MiB>`)**: ホストとの制御メッセージ（CBOR 要求／応答）およびプロセスブロック I/O バッファ専用の LIFO 固定アリーナ。`soraoto_alloc` / `soraoto_free` がカーソルを O(1) で進退させ、フラグメンテーションを構造的に排除する。
- **`RUNTIME` (`PluginRuntime`)**: `state`, `config_bytes`（4 KiB）, `param_norm[37]`, および `GuitarEngine` を単一の静的領域に保持する。
- **`GuitarEngine` 内の主要固定バッファ**:

| モジュール | バッファ | 要素数 / 型 | 用途・設計根拠 |
| --- | --- | --- | --- |
| `PhysicalString` × 6 | `ring_y`, `ring_x` | `4096 + 4` × `f32` | 96 kHz で低音 D2 (73.4 Hz ≈ 1308 samples) を余裕収容。末尾 `+4` ミラーにより `v128_load` 1 回で 4 点ラグランジュ補間をラップ分岐なし実行 |
| `PhysicalString` × 6 | `comb_buf` | `1024` × `f32` | ピッキング位置コムおよびハーモニクス強化コム用遅延線 |
| `BodyConvolver` | `h0_rev_l/r`, `hist` | `128` / `256` × `f32` | Partition 0 直接 FIR 用。2 倍長リング `hist[256]` によりラップ分岐ゼロの連続 SIMD ドット積を実現 |
| `BodyConvolver` | `ir_re/im_l/r`, `fdl_re/im` | `47 × 129` × `f32` | 6144-tap IR の Partition 1..47（256 点 FFT のエルミート対称 129 ビン）周波数遅延線 |
| `BodyConvolver` | `diff1..3_l/r` | `384 / 640 / 896` × `f32` | 3 段 Schroeder ディフューザ（48 / 96 kHz 両対応） |
| `BodyConvolver` | `er_buf_l/r` | `2048` × `f32` | 拡散後 4 タップブース ER 遅延線（最大 42.6 ms @ 48 kHz） |
| `BodyConvolver` | `fdn_buf` | `8 × 2560` × `f32` | 変調 8ch Hadamard FDN 遅延線（最大 53 ms @ 48 kHz / 26.6 ms @ 96 kHz） |
| `BodyConvolver` | `itd_buf_l/r` | `64` × `f32` | $>260\,\text{Hz}$ デュアルマイク ITD（最大 1.33 ms @ 48 kHz） |
| 静的 ROM (`generated_body_irs.rs`) | `BODY_IR_*` × 8 | `8 × 2 × 6144` × `i16` | 全 4 モデル × Rosewood / Mahogany 専用 IR（計 約 192 KiB）。切替時の実行時 RAM 増加ゼロ |

### 2.3 セグメント一括処理とブロックサイズ不変性

`soraoto_plugin_process`（WASM）および `Timeline::render`（CLI）は、ブロック内のイベント時刻とパラメータオートメーション区間の境界を走査し、アクティブな線形ランプが存在しない区間は次のイベント位置までを一括して `GuitarEngine::process_block(&mut out_l[i..seg_end], &mut out_r[i..seg_end])` へ渡す。  
さらに `BodyConvolver` の 128 サンプル分割畳み込みは内部カウンタ `block_pos` で独立管理されるため、ホストのブロックサイズ（`1` / `37` / `128` / `512` 等）にかかわらず **ビット完全一致（Block-Size Invariance）** を保証する。

---

## 3. WASM `simd128` 最適化とリアルタイム性能設計

### 3.1 分岐なし SIMD 数学近似 (`crates/guitar-phys-core/src/math.rs`)

外部クレート・ホストインポートゼロのまま `core::arch::wasm32` で 4 レーン並列の高速数学関数を実装している。

| 関数 | アルゴリズム | 精度・特徴 |
| --- | --- | --- |
| `sin_f32x4` / `cos_f32x4` | `f32x4_nearest` レンジリダクション + ビットマスク象限折り返し + 7 次ミニマックス多項式 | スカラー `sin_f32` との誤差 $\sim 10^{-6}$、完全分岐なし |
| `exp2_f32x4` / `exp_f32x4` | `f32x4_floor` 整数・小数分離 + 6 次ミニマックス多項式 + IEEE-754 指数部シフト | オーディオ帯域で誤差 $< 2 \times 10^{-7}$、完全分岐なし |
| `sanitize_f32x4` | 指数部 `0x7f80_0000` マスク比較 + `v128_andnot` | 3 命令で 4 レーン同時に NaN / Inf を 0 化 |
| `clamp_f32x4` | `f32x4_pmin(hi, f32x4_pmax(lo, x))` | 2 命令、`NaN` は `lo` へ安全マップ |
| スカラー `ln_f32` / `atan_f32` | 仮数正規化 / 9 次ミニマックス多項式 | `log` スケール展開・分散 APF 位相遅延計算用（誤差 $< 10^{-5}$） |

### 3.2 モジュール別 `simd128` ベクトル化設計

| 処理箇所 | SIMD 実装方式 | 効果 |
| --- | --- | --- |
| **6 弦ビブラート LFO** (`lib.rs`) | `GuitarEngine::process_block` で 6 弦分の位相を収集し `sin_f32x4` を 1〜2 回で一括計算 | 全弦ビブラート時の LFO 追加コストを実質ゼロ化 |
| **ラグランジュ 3 次分数遅延** (`string_wg.rs`) | `read_lagrange3_dual` で $y/x$ の `f32x4_floor` を並列実行し、ミラー領域付きリングから連続 4 点を単一 `v128_load` で取得・内積 | 毎サンプルのラップ分岐と個別ロードを排除 |
| **弦ループフィルタ群** (`string_wg.rs`) | 2 段 LPF・対称 3 タップ摩擦 FIR・1 次 APF×2・2 次 APF を $y/x$ 2 レーン並列実行 | 偏波 2 系統の命令数を半減 |
| **Partition 0 FIR** (`body_convolver.rs`) | `dot128_stereo`: 2× アンロール `v128_load`（8 サンプル／反復）で L/R 同時積和 + 2 段シャッフル水平加算 | ゼロレイテンシ直達部（128 タップ × 2ch）を 32 FMA/ch で完了 |
| **256 点 Radix-2 FFT** (`body_convolver.rs`) | 事前配置のステージ別連続ツイストルテーブル（`tw_stage_cos/sin`）を用い、`len = 8..=256` の全 6 ステージを 4 バタフライ同時 `f32x4` 化 | 128 サンプル毎の FFT / IFFT コストを大幅削減 |
| **FDL 複素積和** (`body_convolver.rs`) | 47 パーティション × 129 ビン × L/R を 4 ビン同時 `f32x4` 複素積和し、IFFT 結果を `sanitize_f32x4` で書き出し | 128 ms 長尺 IR の周波数領域演算を高速化 |
| **8ch 変調 Hadamard FDN** (`body_convolver.rs`) | 8ch を 2 グループ×4 レーンの `f32x4` で位相更新・`sin_f32x4` LFO・線形補間・吸音 LPF・`hadamard4_unnorm` × 2 + 最終バタフライ | 8×8 直交行列混合を乗算ゼロの SIMD バタフライで完結 |
| **ボディ後段フィルタ群** (`body_convolver.rs`) | Air Biquad・High-Shelf・FDN HPF/LPF・3 段ディフューザ・DC ブロッカを L/R ペア SIMD 化 | ステレオ後処理のスカラ冗長演算を削減 |

---

## 4. インクリメンタルキャッシュ・パラメータ分離・決定性設計

### 4.1 ホットパス定数キャッシュ（ブロック長不変の維持）

`process_sample_inner` 内の毎サンプル超越関数（`exp2`, `exp`, `atan`, `cos`, `sin`）と除算を削減するため、**ブロック長に一切依存しない値一致ベース**のキャッシュを採用している。

- **`prepare()` 事前計算**: サンプルレート依存の全 1 次 LPF・エンベロープ時定数・フレットビビり 2 極共振器・2 次分散 APF 極余弦・ファントム倍音 BPF を初期化時に確定。
- **ピッチ／連成キャッシュ (`cached_pitch`, `cached_body_modes`)**: 合計ピッチとボディ 3 モード周波数が一致する定常区間では `f0_y`, `period_y`, `pitch_hf_scale`, `body_couple` を再利用。
- **減衰・位相遅延キャッシュ (`cached_tf_y/x`, `cached_hf_stage_y/x`, `cached_disp_c/f0`)**: 定常サステイン中の $g_{y/x}$・$\tau_{\text{lp}}$・$\tau_{\text{disp}}$ 再計算をスキップ（`disp_f0` は $\pm 0.25\,\text{Hz}$ 以内で再利用）。
- **squeak 共振器 2 次テイラー近似**: 基準 2 フォルマントの $\cos w, \sin w$ をキャッシュし、スライド中の周波数スイープは乗算のみの 2 次テイラー近似で更新（毎サンプル三角関数ゼロ）。

### 4.2 重処理パラメータと軽量オートメーションパラメータの分離

| フラグ | 対象パラメータ | 再計算範囲 | スムージング |
| --- | --- | --- | --- |
| `body_dirty` | `guitar_model`, `body_wood`, `body_size`, `room_size` | 6144-tap IR ロード／sinc リサンプリング／FFT 再パーティション、FDN 遅延長、双方向 A0/T(1,1) 共振器 | 切替時即反映（`automation: none`） |
| `body_air_dirty` | `body_air_resonance` | A0 ピーキング・バイカッド係数および双方向 A0/T(1,1) 帰還ゲインのみ更新（IR / FDN 非再構築） | 係数即時更新 |
| `body_fast_dirty` | `body_mix`, `body_brightness`, `stereo_width`, `mic_blend`, `room_mix` | `BodyConvolver::set_fast_params()` のみ（FFT / Biquad / FDN 再構築ゼロ） | 45 Hz（約 $3.5\,\text{ms}$）1 次 LPF で毎サンプル補間しジッパーノイズを完全排除 |

### 4.3 ゼロチャタリング自動スリープと決定性

- **ウェイク／スリープヒステリシス**: `PhysicalString` はノート発音または共鳴入力で `has_energy = true` になった後、励振・弦振幅・エンベロープ・$C^1$ クロスフェードテール・squeak・離弦パフのすべてが `-110 dB` 未満で `120 ms` 連続静寂になるまで処理を維持し、その後ウェーブガイドを一括ゼロクリアしてスリープする。これによりゼロクロス付近でのゲートチャタリングとミュート後の残留ゴーストを防止する。 指擦れ音は、聴こえない大きさまで減衰したとき、または `squeak_level` で切られているときに `squeak_env` を 0 にするため、弦の休止を妨げない。
- **別のプラグインへの組み込み**: `PhysicalString::init` と `BodyConvolver::init` は、`new` と同じ状態を静的メモリの上に直接作る。スタックの小さい Wasm でも、大きな構造体をスタックへ複製せずに使える。`Articulation::Normal` を 0 にしてあり、ゼロで埋めたメモリはそのまま有効な値である（`from_id` は ABI の番号 1 も受け付ける）。
- **完全決定性 PRNG**: すべてのノイズ・ヒューマナイズ・微細ピッチ揺らぎは固定シード初期化の Xorshift64* (`math::Rng`) を使用し、`soraoto_plugin_reset(seed)` で完全に再現可能である。

---

## 5. メタデータ＆最小位相 Body IR 生成パイプライン (`tools/`)

```mermaid
flowchart TD
    M1["metadata/descriptor.json"] --> GEN["tools/generate_metadata.py"]
    M2["metadata/presets.json"] --> GEN
    GEN --> CBOR["target/generated/guitar-phys_descriptor.cbor"]
    GEN --> PROF["crates/guitar-phys-core/src/generated_profiles.rs"]
    GEN --> DESC["crates/guitar-phys-wasm/src/generated_descriptor.rs"]

    IRGEN["tools/generate_body_irs.py\n(4 Models × Rosewood/Mahogany = 8 IRs)"] --> IRS["crates/guitar-phys-core/src/generated_body_irs.rs"]

    PROF --> BUILD["cargo build -p guitar-phys-wasm\n--target wasm32-unknown-unknown --release"]
    DESC --> BUILD
    IRS --> BUILD

    CBOR --> EMB["tools/append_custom_sections.py"]
    IFACE["metadata/interface.soraoto"] --> EMB
    BUILD --> WASM["target/.../guitar_phys_wasm.wasm"]
    WASM --> EMB
    EMB --> DIST["dist/guitar-phys.wasm"]
```

- **CBOR 正準エンコード**: `generate_metadata.py` はマップキーを UTF-8 バイト昇順ソートした決定論的 CBOR を生成し、`guitar-phys-wasm` の `GET_DESCRIPTOR` 応答バイト列と `soraoto.plugin.v1` カスタムセクションが 1 バイトも違わず一致することを `tests/wasm/abi-conformance.test.mjs` で検証する。
- **オフライン Body IR 合成**: `generate_body_irs.py` は 8 本すべての IR（6144 samples × L/R × `i16`）を固定シードで決定論的に合成するため、再実行してもビット完全一致の Rust ソースを出力する。
- **WASM バイナリ品質**: `Cargo.toml` の `[profile.release]`（`opt-level = 3`, `lto = true`, `codegen-units = 1`, `panic = "abort"`）とカスタムセクション埋込により、外部インポート 0・約 858 KiB の自己完結型 Core Wasm を生成する。
