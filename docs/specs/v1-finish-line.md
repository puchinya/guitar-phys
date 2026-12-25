# GuitarPhys v1.0.0 完了仕様書（Finish Line & Evaluation Suite）

本書は、`GuitarPhys` の物理モデリング音源としての **最終到達点（Option A：完全物理合成 `v1.0.0`）**、全 7 領域の網羅項目、意図的にスコープ外とする境界線、および完了判定ゲート（Definition of Done）を確定する正本ドキュメントである。

---

## 1. 方針と設計境界（Option A：完全物理合成）

- **基本方針**：外部録音サンプルや実測 WAV ライブラリに一切依存せず、`#![no_std]`・ゼロヒープ・ゼロレイテンシ・ホストインポート 0・完全ビット決定性・ブロックサイズ不変・`< 1 MiB` Core Wasm (`simd128`) の範囲内で、物理モデリングによるアコースティックギター表現の到達点を完成させる。
- **パラメータ・ABI 互換性**：現行 ABI 1.0（全 37 パラメータ / 4 モデル / 10 ファクトリプリセット / 15 アーティキュレーション）をそのまま維持する。

---

## 2. 全 7 領域の物理モデリング完全マップ（全 20 項目完了）

| 領域 | v1.0.0 で完遂した全追加項目（20 項目） | スコープ外（意図的にやらない線引き） |
| --- | --- | --- |
| **1. 弦振動・非線形物理** | ① 張力ピッチグライドの $A^2/L^2$ 2 乗化＋$t=0$ 即時ピーク単調緩和<br>② 2 段ループ LPF の基音 $\omega_0$ 厳密位相遅延補償（高フレット／パームミュート）<br>③ 2 次分散 APF 極周波数の基音 $f_0$ 追従化（$2.6 f_0$）<br>④ フレットビビりのウェーブガイド内 $C^1$ 片側ソフト反射連成（$f_0$ 同期） | 2D/3D FDTD 弦 PDE、独立ねじり波遅延線 |
| **2. 励振系（ピック／指／爪）** | ⑤ 巻弦ピック擦過の巻線ピッチ同期マイクロ・チャープ化<br>⑥ 同フレット再ピッキングの「接触ダンプ→離弦」2 フェーズ物理<br>⑦ Pull-off の水平偏波優位＆広指腹コム化／Hammer-on の垂直衝撃＆フレット接触過渡 | ピック弾塑性接触の毎サンプル非線形 ODE 反復ソルバ |
| **3. 左手メカニクス＆奏法** | ⑧ コードチェンジ離弦パフ（`lift_out`）の開放弦ピッチ化（カポ込み）<br>⑨ Palm Mute 時のブリッジ際境界剛性による微小ピッチ上昇（$+4\text{–}8\,\text{cent}$）<br>⑩ 2 フォルマント指擦れ音（Squeak）へのスティック・スリップ微細変調 | 4 本指生体力学運指 AI・コード進行先読み（DSL／ホスト側の責務） |
| **4. ブリッジ連成＆弦間共鳴** | ⑪ 双方向ボディ共振器への裏板 `B1` モード追加＋IR／プロファイル／共振器／A0 EQ のモード周波数・`body_size` ワープ率完全統一<br>⑫ 弦間共鳴バスの帯域拡張（`65 Hz HPF .. 1750 Hz LPF`）と開放弦ハロー最適化 | 6 弦 × 2 偏波（12×12）完全結合散乱行列 |
| **5. ボディ放射＆Body IR** | ⑬ 水平偏波（$x$）ブリッジ・ロッキング T(2,1) クロスダイポール放射分離<br>⑭ `bridge_tilt` への木質帯域整形（`240 Hz .. 3.4 kHz`、生ピエゾ感除去）<br>⑮ ボディ打撃（`tap_sum`）専用の A0 空気室＋表板ゴルペ共振パス<br>⑯ 96 kHz 以上動作時の低域 A0/T(1,1) テイル延長（48 kHz 時は負荷・色付けゼロ）<br>⑰ 純物理合成 IR の初期 `1–15 ms` 直交異方性木目分散・早期ブリッジプレート過渡仕上げ | 実時間 3D 表板 FEM/FDTD、非線形座屈、実行時の外部 WAV IR 任意ロード |
| **6. デュアルマイク＆ルーム** | ⑱ 8ch Hadamard FDN の全 8ch 直交ステレオ出力タップ化（初期エコー密度 2 倍）<br>⑲ Jot 方式の遅延長比例 2 バンド吸音フィルタ（各遅延線独立 $T_{60,\text{low}} / T_{60,\text{high}}$）＋ディフューザ前段／後段ハイブリッド ER | 外部長尺コンボリューションリバーブ、空間レイトレーシング（DAW 側責務） |
| **7. 出力ダイナミクス** | ⑳ ステレオリンク True-RMS オプティカルレベラー検出器への 130 Hz サイドチェイン HPF（低音弦による高音弦ポンピング防止） | マルチバンドコンプ、テープサチュレーション、マスタリング EQ（ミックス工程責務） |

---

## 3. 完了判定ゲート（Definition of Done）

| ゲート | 完了基準 |
| --- | --- |
| **① 構造完了** | 上記 20 項目すべてを実装し、全 7 領域の未完了項目を 0 件とする。 |
| **② Rust 物理・回帰テスト** | 全ユニット＆物理回帰テスト（高フレット 15F までの音程精度、$t=0$ 張力グライド緩和、開放弦離弦パフ、96 kHz 低域テイル維持、Jot 8ch FDN 残響、ノイズ監査等）が 100% PASS。 |
| **③ WASM ＆ 9 カテゴリ WAV 監査** | `dist/guitar-phys.wasm` が `< 1 MiB`・ホストインポート `0`・ABI 1.0 全 10 プリセット適合 PASS。全サンプル WAV が `python3 tools/analyze_samples.py --check` の全 9 カテゴリを PASS。 |
| **④ 最終試聴承認（人間ゲート）** | 以下の評価用サンプル曲（WAV＋`.guitardsl`）をユーザーが試聴し、楽曲制作向け生アコギ音源として合格と判断した時点で **エンジン開発完了（`v1.0.0` 凍結）** とする。以降はバグ修正・プリセット微調整のみ行う。 |

---

## 4. 最終試聴評価用サンプル曲（WAV ＆ `.guitardsl`）

`cargo run --release -p guitar-phys-cli`（または `--eval-songs` / `--song samples/<file>.guitardsl`）で以下をレンダリングできる。

| WAV 出力（`samples_out/`） | 対応 `.guitardsl`（`samples/`） | 使用モデル / 構成 | 主な試聴評価ポイント |
| --- | --- | --- | --- |
| `12_eval_dynamic_fingerstyle_ballad.wav` | [sample_eval_fingerstyle_ballad.guitardsl](../../samples/sample_eval_fingerstyle_ballad.guitardsl) | Fingerstyle OM (Mahogany + Phosphor Bronze) | `pp→ff` ダイナミクス幅、130 Hz サイドチェイン非ポンピング、7F–14F 高フレット音程＆甘い歌い方、Hammer/Pull 偏波差、開放弦共鳴ハロー、Jot 8ch FDN ルーム |
| `13_eval_acoustic_groove_and_percussion.wav` | [sample_eval_acoustic_groove.guitardsl](../../samples/sample_eval_acoustic_groove.guitardsl) | Dreadnought (Rosewood + 80/20 Bronze) | 16 ビート同フレット再ピッキング（2 フェーズ接触ダンプ）、巻弦マイクロ・チャープ、強奏 $t=0$ 張力グライド、パームミュート微小ピッチ上昇＋ゴルペ胴鳴り、バレーコード離弦パフ、スティック・スリップ指擦れ |
| `14_eval_classical_spanish_romance.wav` | [sample_eval_classical_romance.guitardsl](../../samples/sample_eval_classical_romance.guitardsl) | Nylon Classical Concert (Rosewood) | クラシックナイロン独奏の温かみ、高ポジション 7F–12F の澄んだ余韻、Jot 8ch FDN コンサートルーム、ワイヤーリング／クリックゼロ |
| `06_gozen0jino_page.wav` | [sample_gozen0jino_page.guitardsl](../../samples/sample_gozen0jino_page.guitardsl) | Dreadnought + OM デュオ（フル尺） | 実楽曲全体での伴奏コード＋リードメロディの馴染み・ステレオ分離・長時間安定性 |
| `11_wood_and_string_comparison.wav` | — | Dreadnought 2×2 比較 | Rosewood / Mahogany × Phosphor / 80-20 Bronze の材質差 A/B 比較 |
