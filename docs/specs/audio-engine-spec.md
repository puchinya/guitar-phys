# GuitarPhys 音源仕様書

- **プラグイン ID**: `net.puchinya.soraotodsl.guitar-phys`
- **プラグイン名**: `GuitarPhys`
- **バージョン**: `0.1.1`
- **準拠 ABI**: soraotoDSL Plugin ABI 1.0 (`soraoto.plugin.v1`, `0x00010000`)
- **正本定義**: `metadata/descriptor.json`, `metadata/interface.soraoto`, `metadata/presets.json`

---

## 1. 概要・非機能仕様

`GuitarPhys` は、`#![no_std]` Rust で実装された 6 弦物理モデリング・アコースティックギター音源である。Core Wasm (`wasm32-unknown-unknown` + `simd128`) プラグインとして `soraoto_dsl` / `vscode-guitar-dsl` で動作するほか、ネイティブ Rust ライブラリ（`guitar-phys-core`）として CLI レンダラや将来的な `SuperSynth` 統合にも対応する。

| 項目 | 仕様 |
| --- | --- |
| オーディオ出力 | ステレオ 2ch（Main Out: L / R, `f32`） |
| イベント入力 | 16ch ノートイベントバス（`soraoto-note-v1`） |
| ホストインポート | **0**（完全スタンドアロン Core Wasm） |
| 必須 WASM 拡張 | `simd128` |
| 処理レイテンシ | **0 サンプル**（ゼロレイテンシ分割畳み込み） |
| 推奨テイル長 | `4.5 * sample_rate` サンプル |
| 対応サンプルレート | `8,000 Hz 〜 192,000 Hz`（主要検証: `44.1 / 48 / 96 kHz`） |
| 最大フレーム長（ABI） | `8,192` フレーム / ブロック |
| 決定性・不変性 | **完全ビット決定性**（`deterministic_dsp: true`）、**ブロックサイズ不変**（任意のブロック分割でビット一致） |
| 最大同時インスタンス | 64（仕様宣言値） |
| 埋め込みカスタムセクション | `soraoto.plugin.v1`（CBOR Descriptor）, `soraoto.interface`（DSL テキスト） |

---

## 2. ギターモデル・ファクトリプリセット仕様

全 4 種類のファクトリモデル（Program List ID `1`: *Factory Guitar Models*）を提供する。

| Preset / Program ID | Enum 値 (`guitar_model`) | 表示名 | 音響キャラクター・想定用途 |
| :---: | --- | --- | --- |
| `1` | `steel_dreadnought` | Steel Dreadnought | スプルース／ローズウッド系ドレッドノート。A0 ≈ 98 Hz / T(1,1) ≈ 192 Hz。伴奏ストローク・弾き語り向け。 |
| `2` | `steel_fingerstyle` | Steel Fingerstyle OM | 小ぶりな OM / コンサートボディ。A0 ≈ 103 Hz / T(1,1) ≈ 200 Hz。フィンガーピッキング・ソロギター向け。 |
| `3` | `steel_bright_pick` | Steel Bright Pick | ブリッジ寄りピッキングと明瞭な高域減衰設定。16ビートカッティング・ポップス伴奏向け。 |
| `4` | `nylon_classical` | Nylon Classical Concert | ファンブレーシング・シダー／ローズウッドのクラシックギター。低非調和性ナイロン弦（1〜3弦プレーン、4〜6弦巻弦）、A0 ≈ 92 Hz / T(1,1) ≈ 182 Hz。 |

---

## 3. チューニング・弦モード仕様

### 3.1 チューニングプリセット (`tuning_preset`, ID 4)

開放弦の基準 MIDI ノート番号（1弦高音 → 6弦低音）。`capo`（ID 5, `0..12`）設定時は全弦に `+capo` 半音が加算される。

| Index | Enum 値 | 1弦 | 2弦 | 3弦 | 4弦 | 5弦 | 6弦 |
| :---: | --- | :---: | :---: | :---: | :---: | :---: | :---: |
| `0` | `standard` | E4 (64) | B3 (59) | G3 (55) | D3 (50) | A2 (45) | E2 (40) |
| `1` | `drop_d` | E4 (64) | B3 (59) | G3 (55) | D3 (50) | A2 (45) | D2 (38) |
| `2` | `dadgad` | D4 (62) | A3 (57) | G3 (55) | D3 (50) | A2 (45) | D2 (38) |
| `3` | `open_g` | D4 (62) | B3 (59) | G3 (55) | D3 (50) | G2 (43) | D2 (38) |
| `4` | `open_d` | D4 (62) | A3 (57) | F#3 (54) | D3 (50) | A2 (45) | D2 (38) |

### 3.2 弦割り当てモード (`string_mode`, ID 3)

ノートイベントで `Guitar String`（1〜6）が明示された場合はその物理弦を使用する。省略時は以下に従う。

- **`strict_6string` (`0`, デフォルト)**: 指板上で押弦可能な弦（`0 <= fret <= 24 - capo`）から「非発音中の弦 → 前回フレットからの移動量最小 → 低フレット優先 → 低番号弦優先」の決定論的優先順位で選択する。
- **`poly_fallback` (`1`)**: まず `strict_6string` と同様に空き弦を探し、押弦可能な弦がすべて発音中の場合は、現在非発音中の弦から開放音高が最も近い弦へ退避割り当てを行い、鍵盤／汎用 MIDI 和音入力時の不自然なボイススティールを抑制する。

---

## 4. パラメータ仕様（全 35 パラメータ）

コントロールモジュレーション最大クォンタムは `64` サンプル。`automation: sample_accurate` かつ `interpolation: linear` の項目はブロック内ランプ補間に対応する。

| ID | Path | 型 / 単位 | 範囲 | デフォルト | 補間 / オートメーション | 機能概要 |
| :---: | --- | --- | --- | :---: | --- | --- |
| 1 | `master_gain` | float (norm) | `0.0..1.0` | `0.72` | linear / sample_accurate | マスター出力ゲイン（平滑化あり） |
| 2 | `guitar_model` | enum | `0..3` | `steel_dreadnought` | step / none | 物理モデル＆専用 Body IR 切替 |
| 3 | `string_mode` | enum | `0..1` | `strict_6string` | step / none | 弦割り当てモード（`strict_6string` / `poly_fallback`） |
| 4 | `tuning_preset` | enum | `0..4` | `standard` | step / none | 6弦チューニングプリセット |
| 5 | `capo` | int | `0..12` | `0` | step / none | カポタスト位置（半音） |
| 6 | `pick_position` | float (norm) | `0.05..0.50` | `0.20` | linear / sample_accurate | 弦長比でのピッキング位置（0.05=ブリッジ寄り、0.50=12F中央） |
| 7 | `pick_hardness` | float (norm) | `0.0..1.0` | `0.58` | linear / sample_accurate | ピック硬さ（パルス幅・LPF・コムノッチ深さに連動） |
| 8 | `pick_noise` | float (norm) | `0.0..1.0` | `0.36` | linear / sample_accurate | ピック／爪の弦擦過トランジェント量 |
| 9 | `finger_mix` | float (norm) | `0.0..1.0` | `0.0` | linear / sample_accurate | 指弾きブレンド（パルス幅・コム幅・爪グリントに連動） |
| 10 | `fret_buzz` | float (norm) | `0.0..1.0` | `0.22` | linear / sample_accurate | 強弾き大振幅時のフレット接触ビビり量 |
| 11 | `squeak_level` | float (norm) | `0.0..1.0` | `0.32` | linear / sample_accurate | 巻弦スライド・コードチェンジ離弦時の指擦れ音 |
| 12 | `string_damping` | float (norm) | `0.0..1.0` | `0.30` | linear / sample_accurate | 弦全体の減衰速度・高域損失 |
| 13 | `inharmonicity` | float (norm) | `0.0..1.0` | `0.42` | linear / sample_accurate | 弦剛性による倍音非調和性（分散オールパス係数） |
| 14 | `palm_mute_depth` | float (norm) | `0.0..1.0` | `0.72` | linear / sample_accurate | パームミュート時の減衰・こもり深さ |
| 15 | `pitch_glide` | float (norm) | `0.0..1.0` | `0.38` | linear / sample_accurate | 強アタック直後の張力変動ピッチ沈み込み量 |
| 16 | `sympathetic_level` | float (norm) | `0.0..1.0` | `0.28` | linear / sample_accurate | ブリッジ経由の他弦共鳴レベル |
| 17 | `tuning_drift` | float (cent) | `0.0..15.0` | `1.8` | linear / sample_accurate | 発音ごとの微小音程ゆらぎ最大幅（cent） |
| 18 | `polarization_coupling` | float (norm) | `0.0..1.0` | `0.45` | linear / sample_accurate | 垂直 y / 水平 x 偏波間のエネルギー結合率 |
| 19 | `body_size` | float (norm) | `0.0..1.0` | `0.58` | step / none | ボディサイズ（IR 全体の時間軸ワープ＋A0 周波数移動） |
| 20 | `body_mix` | float (norm) | `0.0..1.0` | `0.78` | linear / sample_accurate | ダイレクトサドル音とボディ共鳴 IR のブレンド |
| 21 | `body_air_resonance` | float (norm) | `0.0..1.0` | `0.64` | linear / sample_accurate | ヘルムホルツ A0 空気共鳴ピーキング（±4.2 dB） |
| 22 | `body_brightness` | float (norm) | `0.0..1.0` | `0.52` | linear / sample_accurate | 2.1 kHz ハイシェルフによるボディ明度調整 |
| 23 | `stereo_width` | float (norm) | `0.0..1.0` | `0.56` | linear / sample_accurate | M/S ステレオ幅＋弦別空間パン幅＋ルーム広がり |
| 24 | `mic_blend` | float (norm) | `0.0..1.0` | `0.48` | linear / sample_accurate | 仮想デュアルマイク配分（0=サウンドホール寄り、1=12F寄り） |
| 25 | `vibrato_rate` | float (Hz) | `1.0..10.0` | `5.4` | linear / sample_accurate | ビブラート周期（Hz） |
| 26 | `vibrato_depth` | float (cent) | `0.0..80.0` | `22.0` | linear / sample_accurate | ビブラート最大深さ（cent） |
| 27 | `strum_speed` | float (norm) | `0.0..1.0` | `0.50` | linear / sample_accurate | ストローク掃引速度（0=58 ms、0.5=30 ms、1=13 ms @100 BPM） |
| 28 | `strum_tempo_sync` | float (norm) | `0.0..1.0` | `0.70` | linear / sample_accurate | テンポ（BPM）へのストローク速度追従度 |
| 29 | `strum_vel_speed` | float (norm) | `0.0..1.0` | `0.60` | linear / sample_accurate | ベロシティによる掃引速度＆ピッキング位置連動度 |
| 30 | `strum_curve` | float (norm) | `-1.0..1.0` | `0.25` | linear / sample_accurate | 手首の非線形加速カーブ（正=加速、負=減速） |
| 31 | `strum_up_strings` | int | `2..6` | `4` | step / none | アップストロークで主に弾く高音側弦本数 |
| 32 | `strum_humanize` | float (norm) | `0.0..1.0` | `0.35` | linear / sample_accurate | タイミング・ベロシティ・ピッキング位置の揺らぎ |
| 33 | `chord_change_gap` | float (norm) | `0.0..1.0` | `0.40` | linear / sample_accurate | コードチェンジ直前の左手離弦ミュートギャップ |
| 34 | `room_mix` | float (norm) | `0.0..1.0` | `0.35` | linear / sample_accurate | 4ch FDN スタジオルーム残響ミックス（0=完全ドライ） |
| 35 | `room_size` | float (norm) | `0.0..1.0` | `0.45` | step / none | ルームサイズ（遅延長・RT60 0.19〜0.95s・高域吸音） |

---

## 5. イベント・アーティキュレーション・エクスプレッション仕様

### 5.1 アーティキュレーション（全 15 種）

| ID | Semantic ID | 名称 | 動作仕様 |
| :---: | --- | --- | --- |
| `1` | `normal` | Normal | 標準ピッキング／指弾き |
| `2` | `hammer` | Hammer-On | 発音中弦のレガート上行（旧波形の均一減衰＋クロスフェードで基音相殺を防止、フレット打撃タップ付加） |
| `3` | `pull` | Pull-Off | 発音中弦のレガート下行（左手弾き出し励振） |
| `4` | `slide` | Slide | 52 ms 連続スライド（$C^\infty$ フレット通過ディテント、フレット通過タップ・微小減衰・巻弦摩擦音あり） |
| `5` | `gliss` | Glissando | 85 ms 広域グリッサンド（軽めのフレットディテント＋摩擦音） |
| `6` | `bend` | Bend | `Pitch Bend` エクスプレッション連動のチョーキング（張力増に伴う明度上昇あり） |
| `7` | `vibrato` | Vibrato | 初期ビブラート深さ `0.75` 付き発音 |
| `8` | `mute` | Mute | 5 ms の高速ハードミュート＋ボディタッチ音 |
| `9` | `palm_mute` | Palm Mute | 強いブリッジ側ダンピング＋低域パンチ維持＋ボディタップ |
| `10` | `harmonic` | Harmonic | ナチュラル／人工ハーモニクス（対応ノード: `12F`=2倍音, `7F/19F`=3倍音, `5F`=4倍音, `4F/9F`=5倍音, `3F`=6倍音、自動 Let Ring） |
| `11` | `dead_note` | Dead Note | 短減衰（~36 ms）のパーカッシブなミュート音 |
| `12` | `vendor:...:brush` | Brush | コードブラッシング音（短減衰＋帯域制限された擦過音＋ボディタップ） |
| `13` | `vendor:...:let_ring` | Let Ring | `NoteOff` 後も自然減衰を維持 |
| `14` | `staccato` | Staccato | 65 ms 経過後に自動ダンピングへ移行 |
| `15` | `accent` | Accent | ベロシティ `1.22x` ブースト（上限 `1.15`） |

### 5.2 ノートエクスプレッション & コントローラ

| 種別 | ID | 名称 | 範囲 / 値 | 仕様 |
| --- | :---: | --- | --- | --- |
| Numeric Expr | `1` | Pitch Bend | `-24.0..+24.0` semitone | 発音中ノートの連続ベンド（~1.4 ms 平滑化） |
| Numeric Expr | `2` | Pressure | `0.0..1.0` | 発音中ノートの追加ダンピング／ミュート圧力 |
| Numeric Expr | `3` | Timbre (Pick Pos) | `0.0..1.0` | 後続アタックのピッキング位置上書き（`0.05..0.50`） |
| Numeric Expr | `6` | Brightness | `0.0..1.0` | 発音中ノートの高域減衰バランス調整 |
| Numeric Expr | `7` | Vibrato Depth | `0.0..1.0` | 発音中ノートのビブラート深さ（~25 ms 平滑化） |
| One-shot Int | `0x10001` | Guitar String | `1..6`（`0`=自動） | 発音する物理弦の明示指定 |
| One-shot Int | `0x10002` | Guitar Fret | `0..24`（`-1`=自動） | 押弦フレットの明示指定 |
| One-shot Int | `0x10003` | Pick Direction | `0`=Auto, `1`=Down, `2`=Up, `3`=Finger, `4`=Thumb | ピッキング方向・奏法指定 |
| One-shot Int | `0x10004` | Harmonic Node | `0..19` | ハーモニクス節フレット指定 |
| Controller | `1` | `guitar.palm_mute` | `0.0..1.0` | リアルタイム・パームミュート深さ |
| Controller | `2` | `guitar.let_ring` | `0.0..1.0` (`>=0.5` ON) | サステイン維持（ペダル相当） |
| Controller | `3` | `guitar.damper` | `0.0..1.0` (立上り `>=0.5`) | 全弦一括ハードミュート（5.5 ms） |
| Controller | `4` | `guitar.pick_position` | `0.0..1.0` | ピッキング位置オーバーライド（`0.05..0.50`） |

---

## 6. 音響品質・自動検証基準

すべての変更は以下の自動検証ゲートを通過することを仕様上の受入条件とする。

1. **Rust ユニット＆音響回帰テスト** (`cargo test -p soraoto-plugin-abi -p guitar-phys-core`, 全 27 テスト):
   - ビット決定性・ブロックサイズ不変性（`1` vs `37` vs `128` サンプル完全一致）
   - 全弦・高フレット音程精度（誤差 `< 12 cents`）
   - ベロシティと RMS・高域比率の単調増加性
   - 6 弦強奏・再ピッキング・NoteOff・ビブラート切替でのクリック／チャタリング禁止（`max|d3| < 0.025` / 強奏全体 `< 0.11`、リミッタ天井飽和サンプル `<= 6`）
   - プルオフ基音維持（`H1 > 1.2 * H2`）＆休符 300 ms 後の残留ノイズ `< 1.5e-4`
   - 高フレット保持音の偏波うねり爆発禁止（25 ms RMS 窓の最小値からの再上昇 `< +1.5 dB`）
   - FDN ルームテイルの高域バズ禁止（`d2/RMS < 0.08`）
   - マルチサンプルレート動作保証（`44.1 / 48 / 96 kHz`）
2. **WASM ABI 1.0 適合テスト** (`node tests/wasm/abi-conformance.test.mjs`):
   - 0 ホストインポート、14 ABI エクスポート、CBOR / Interface カスタムセクション一致、全 4 プリセット発音確認、ビット決定性確認。
3. **WAV 自動ノイズ監査** (`python3 tools/analyze_samples.py --check`):
   - クリップ `0`、天井飽和 `<= 12` サンプル、DC `< 0.001`、最大 `d3 <= 0.14`、定常サステイン `d3 <= 0.060` かつ `d3` クレスト比 `<= 10.5`、サステイン高域バズ `d2/RMS <= 0.10`、L/R 位相相関 `>= 0.20`。
