# GuitarPhys ドキュメント目次

`GuitarPhys` のドキュメント体系と正本（Single Source of Truth）の配置ガイド。

## ドキュメント一覧

| ドキュメント | 役割 | 主な記載内容 |
| --- | --- | --- |
| [README.md](../README.md) | 入口・クイックスタート | 概要、クレート構成、ビルド・テスト・WAV レンダリング手順 |
| [docs/specs/audio-engine-spec.md](specs/audio-engine-spec.md) | **音源仕様書（Interface & Functional Spec）** | ABI 非機能仕様、4 モデル／10 ファクトリプリセット、チューニング・弦モード、Enum 定義（識別子一覧）＆全 37 パラメータ、15 アーティキュレーション、9 カテゴリ自動検証基準 |
| [docs/specs/physical-model-spec.md](specs/physical-model-spec.md) | **物理モデル・数理仕様書（Physics & Math Spec）** | 全体／単一弦／ボディ畳み込みアーキテクチャ図（Mermaid）、デュアル偏波ウェーブガイド・3 帯域損失・分散 APF・双方向 A0/T(1,1)/B1 連成・実ケプストラム Body IR 合成・デュアルマイク・Jot 8ch FDN・出力ダイナミクス・ストローク物理の数理式 |
| [docs/specs/v1-finish-line.md](specs/v1-finish-line.md) | **v1.0.0 完了仕様書（Finish Line & Evaluation Suite）** | 完全物理合成（Option A）の全 7 領域 20 項目完了マップ、スコープ外境界線、完了判定 4 ゲート、最終試聴評価用サンプル曲＆`.guitardsl` 一覧 |
| [docs/design/dsp-architecture.md](design/dsp-architecture.md) | **実装・最適化設計書（Implementation Design）** | クレート責務分離、`#![no_std]` ゼロヒープ固定メモリ設計、WASM ABI 1.0 ライフサイクルと LIFO アリーナ、WASM `simd128` 最適化・キャッシュ戦略、メタデータ＆Body IR 生成パイプライン |

## 正本（Single Source of Truth）と自動生成物

仕様・パラメータ・プリセットを変更する場合は、以下の正本ファイルを更新し、ジェネレータを再実行する。

| 種別 | パス | 役割 / 生成先 |
| --- | --- | --- |
| ABI Descriptor 正本 | [metadata/descriptor.json](../metadata/descriptor.json) | 全 37 パラメータ・15 アーティキュレーション・9 エクスプレッション・4 コントローラの正本 |
| DSL インターフェース正本 | [metadata/interface.soraoto](../metadata/interface.soraoto) | `soraoto.interface` カスタムセクションへ埋め込むインターフェース定義 |
| プリセット＆物理プロファイル正本 | [metadata/presets.json](../metadata/presets.json) | 全 10 ファクトリプリセットおよび 4 物理モデルの弦・励振・ブリッジ・ボディ定数 |
| メタデータ生成スクリプト | [tools/generate_metadata.py](../tools/generate_metadata.py) | `target/generated/guitar-phys_descriptor.cbor`, `generated_profiles.rs`, `generated_descriptor.rs` を生成 |
| Body IR 合成スクリプト | [tools/generate_body_irs.py](../tools/generate_body_irs.py) | 8 本の 6144-tap 因果最小位相 Body IR（`generated_body_irs.rs`）を生成 |
| カスタムセクション埋込 | [tools/append_custom_sections.py](../tools/append_custom_sections.py) | `dist/guitar-phys.wasm` へ `soraoto.plugin.v1` / `soraoto.interface` を埋込 |
| 自動ノイズ監査 | [tools/analyze_samples.py](../tools/analyze_samples.py) | `samples_out/*.wav` に対する 9 カテゴリ聴感ノイズ監査（`--check`） |
