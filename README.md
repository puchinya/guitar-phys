# GuitarPhys

`#![no_std]` Rust（`wasm32-unknown-unknown` + `simd128`）で実装された 6 弦物理モデリング・アコースティックギター音源（`v1.0.1`）。**soraotoDSL Plugin ABI 1.0 (`soraoto.plugin.v1`)** に準拠し、`soraoto_dsl` と `vscode-guitar-dsl` の双方で動作します（将来的な Rust 製 `SuperSynth` への組み込みも想定した ABI 非依存コア設計）。

## 主な特徴

- **6 弦デュアル偏波デジタルウェーブガイド**: 表板垂直（$y$）・水平（$x$）の 2 偏波リングバッファ、4 点 3 次ラグランジュ分数遅延、3 帯域受動損失（広帯域放射損失＋2 段 LPF＋対称 3 タップ $f^2$ 摩擦 FIR）、ハイブリッド 1 次/2 次分散オールパスフィルタとサブセント音程補償、帯域制限ファントム倍音、2 段階「指腹→爪」励振、スイープ 2 フォルマント指擦れ音、$C^1$ 連続フレットビビり＆クロスフェード遷移を搭載。
- **双方向ボディ連成 ＆ トーンウッド切替 128 ms Body IR**: 自己帰還除外型の弦間ブリッジ共鳴バスとパッシブ双方向 Helmholtz A0 / T(1,1) 共振器、ゼロレイテンシ 6144-tap（128.0 ms @ 48 kHz）ステレオ Body IR 分割畳み込み（`simd128` FIR + 256 点 Overlap-Save FFT）、**計 8 本の専用 IR**（4 モデル × Rosewood / Mahogany）、および Phosphor Bronze / 80-20 Bronze 弦素材モデルを搭載。
- **周波数依存デュアルマイク収音 ＆ 8ch スタジオルーム**: サウンドホール側 185 Hz 近接効果ローシェルフ、$>260\,\text{Hz}$ 帯域限定 ITD、3 段 Schroeder ディフューザ、コムレス初期反射（ER）、変調 8ch 直交 Walsh-Hadamard FDN、ステレオリンク True-RMS オプティカルレベラー、透明ピークリミッタ、$C^1$ ソフトシーリングを内蔵。
- **37 パラメータ / 10 ファクトリプリセット / 15 アーティキュレーション**: 4 つの物理ベースモデル（Dreadnought / Fingerstyle OM / Bright Pick / Nylon Classical）に加え、Rosewood・Mahogany × Phosphor・80/20 Bronze の 2×2 プリセット、ヒューマン・コードストロークエンジン、ホストインポート 0、完全ビット決定性、ブロックサイズ不変性を実現。

## ドキュメント

- **[ドキュメント目次](docs/README.md)**: 全ドキュメントの構成と正本（Single Source of Truth）一覧。
- **[音源仕様書](docs/specs/audio-engine-spec.md)**: ABI 1.0 非機能仕様、4 モデル・10 ファクトリプリセット、チューニング、Enum 識別子定義、全 37 パラメータ、15 アーティキュレーション、自動検証基準。
- **[物理モデル・数理仕様書](docs/specs/physical-model-spec.md)**: 物理モデル全体／単一弦／ボディ＆ルームのアーキテクチャ図（Mermaid）と、ウェーブガイド・連成・Body IR 合成・デュアルマイク・8ch FDN・ダイナミクス・ストロークの全数理式。
- **[v1.0.0 完了仕様書](docs/specs/v1-finish-line.md)**: Option A（完全物理合成）の全 7 領域 20 項目完了マップ、スコープ外境界線、完了判定 4 ゲート、および最終試聴評価用サンプル曲＆`.guitardsl` 一覧。
- **[実装・最適化設計書](docs/design/dsp-architecture.md)**: クレート責務分離、`#![no_std]` ゼロヒープ固定メモリ設計、WASM ABI 1.0 ライフサイクルと 1 MiB LIFO アリーナ、`simd128` 最適化、キャッシュ戦略、メタデータ＆Body IR 生成パイプライン。

## ワークスペース構成

- `crates/soraoto-plugin-abi`: `#![no_std]` ABI 1.0 `repr(C)` 構造体、決定論的 CBOR コーデック、LIFO 固定アリーナアロケータ。
- `crates/guitar-phys-core`: `#![no_std]` ABI 非依存の 6 弦物理ギター DSP エンジン（`GuitarEngine`）、デュアル偏波ウェーブガイド、ゼロレイテンシ 6144-tap ステレオ Body IR コンボルバ、8ch Hadamard FDN ルーム、ヒューマン・ストローク計画エンジン。
- `crates/guitar-phys-wasm`: 14 個の `soraoto_plugin_*` ABI エントリポイントを公開するゼロインポート Core Wasm `cdylib`。
- `crates/guitar-phys-cli`: 試聴・音響検証用のネイティブ 48 kHz 16-bit（TPDF ディザ付き）ステレオ WAV レンダラ（`.guitardsl` アコースティックギターデュオ演奏対応）。
- `metadata/`: 仕様正本（`descriptor.json`, `interface.soraoto`, `presets.json`）。
- `docs/`: 音源仕様書（`docs/specs/audio-engine-spec.md`）、物理モデル・数理仕様書（`docs/specs/physical-model-spec.md`）、実装・最適化設計書（`docs/design/dsp-architecture.md`）、目次（`docs/README.md`）。
- `tools/`: メタデータ／CBOR／Rust プロファイル生成（`generate_metadata.py`）、因果最小位相 6144-tap Body IR 合成（`generate_body_irs.py`）、WASM カスタムセクション埋込（`append_custom_sections.py`）、9 カテゴリ WAV ノイズ監査（`analyze_samples.py --check`）。
- `tests/wasm/`: Node.js による WASM ABI 1.0 適合性・全 10 プリセット発音・ビット決定性テスト。

## クイックコマンド

```bash
# 1. CBOR Descriptor・Rust 物理プロファイル・8 本の 6144-tap Body IR を生成
python3 tools/generate_metadata.py
python3 tools/generate_body_irs.py

# 2. ネイティブ Rust ユニット＆音響回帰テストを実行（全 36 テスト）
cargo test -p soraoto-plugin-abi -p guitar-phys-core

# 3. Core Wasm（simd128・ホストインポート 0）をビルドしカスタムセクションを埋込
cargo build -p guitar-phys-wasm --target wasm32-unknown-unknown --release
python3 tools/append_custom_sections.py \
  --input target/wasm32-unknown-unknown/release/guitar_phys_wasm.wasm \
  --output dist/guitar-phys.wasm \
  --descriptor target/generated/guitar-phys_descriptor.cbor \
  --interface metadata/interface.soraoto

# 4. Node.js WASM ABI 1.0 適合テストを実行
node tests/wasm/abi-conformance.test.mjs

# 5. デモ WAV サンプルを samples_out/ へレンダリングし、9 カテゴリノイズ監査を実行
cargo run --release -p guitar-phys-cli
python3 tools/analyze_samples.py --check

# 特定の .guitardsl ファイルのみレンダリング（コード＋メロディのアコギデュオ）
cargo run --release -p guitar-phys-cli -- \
  --song samples/sample_gozen0jino_page.guitardsl \
  --strum-speed 0.50 --strum-tempo-sync 0.70 --strum-vel-speed 0.60 \
  --strum-curve 0.25 --strum-up-strings 4 --strum-humanize 0.35 --chord-change-gap 0.40

# v1.0.0 最終試聴評価用サンプル曲（12..14）のみレンダリング
cargo run --release -p guitar-phys-cli -- --eval-songs
```
