# master-thesis-story-generation

## 1. Overview

本リポジトリは，修士研究「外部記憶と RLAIF による長編物語続編生成：内容整合性と作者文体の両立」に関する実装コードを整理したものです。

本研究の目的は，長編小説の前半部分を入力として，物語全体の設定・人物関係・出来事・伏線・世界観制約を外部記憶として構造化し，その情報を用いて内容整合性を保ちながら自然な続編を生成することです。特に，長編物語生成では，入力可能なトークン長に制限があるため，原文全体をそのまま大規模言語モデルに与えることができません。そのため，本研究では，前半部分の内容を Story Bible，Knowledge Graph，ベクトルインデックスなどの外部記憶として整理し，RAG / KG-RAG によって必要な根拠情報を検索・利用するパイプラインを構築しています。

本リポジトリでは，主に Phase0 から Phase3 までの実装を対象としています。Phase0 では，原文テキストから Story Bible，Knowledge Graph，チャンク，埋め込み，ベクトルインデックスを構築します。Phase1 では，RAG / KG-RAG によって Story Bible 内の情報が原文のどの箇所に基づくものかを検索・検証し，後続生成に使用する memory を構築します。Phase2 では，検証済み memory を用いて後半部分の章単位アウトラインを生成します。Phase3 では，生成されたアウトラインと外部記憶を用いて，章単位の続編本文を生成します。

なお，Phase4 として予定している RLAIF / DPO による文体アライメントは，本研究全体の将来的な構想に含まれますが，本リポジトリでは主に内容整合性を扱うための外部記憶構築，KG-RAG，アウトライン生成，章単位本文生成までの実装を中心に整理しています。

著作権および API key の管理のため，本リポジトリには原文全文，API key，大規模な中間生成物，FAISS index，embedding ファイルなどは含めていません。必要に応じて，コードの実行方法やデータ形式を確認するための sample data のみを用意する予定です。

## 2. Research Background

長編物語の続編生成では，単に自然で流暢な文章を生成するだけでは不十分です。物語前半で提示された人物関係，事件の因果関係，未回収の伏線，世界観制約，人物の目的や動機などを維持しながら，後半の展開を生成する必要があります。しかし，大規模言語モデルには入力トークン長の制限があるため，長編小説の前半全体を常に入力として与えることは困難です。その結果，物語前半で成立していた設定や人物関係が後続生成で失われ，内容の矛盾が生じる可能性があります。

この問題に対して，RAG は関連文書を検索して生成に利用できるため，局所的な根拠情報を補う方法として有効です。しかし，一般的な RAG は局所検索には強い一方で，物語全体の構造，人物関係，伏線，時系列，世界観制約などを体系的に保持することは難しいという課題があります。また，GraphRAG や KG-RAG は，知識グラフを用いて人物・事件・場所・組織などの関係を明示的に扱うことで，内容整合性の向上に有効であると考えられますが，主に意味的・関係的な情報を扱うため，作者特有の文体や語り口を直接保持することは難しいです。

一方で，RLHF や PPO などを用いた文体アライメントは，人手によるフィードバックを必要とする場合が多く，大規模データに対して低コストに適用することが難しいという問題があります。そのため，本研究では，内容整合性と作者文体を一つの処理で同時に扱うのではなく，両者を分離して設計します。内容整合性については，Story Bible，Knowledge Graph，ベクトルインデックス，RAG / KG-RAG などの外部記憶によって管理し，作者文体については，今後 RLAIF / DPO による自動フィードバックを用いた文体アライメントとして扱う方針です。

本実装では，まず内容整合性の確保に重点を置き，前半部分の原文から階層的な Story Bible と Knowledge Graph を構築し，RAG / KG-RAG によって後半生成に必要な根拠情報を取得する仕組みを実装しています。これにより，長編小説の続編生成において，全文を毎回入力しなくても，必要な根拠情報を外部記憶から検索し，人物関係，事件進行，伏線，世界観制約などを考慮したアウトライン生成および章単位本文生成を行うことを目指します。

## 3. System Pipeline

本リポジトリの現在の主な実装ルートは，**KG-RAG に基づく内容整合性重視の長編物語続編生成パイプライン**です。通常の RAG 版や KG-assisted 版の実験コードも一部残していますが，現在の Phase2 / Phase3 では主に `phase1/phase1_kg_rag` の出力を利用しています。

現在の実験実行に基づく進捗は以下の通りです。これらの数値は，現在の入力データおよび設定に基づくものであり，今後の実験条件によって変化する可能性があります。

* Phase0 では，Story Bible と基礎 Knowledge Graph の構築が完了しています。
* 現在の基礎 KG は 158 nodes / 358 edges であり，paragraph chunk を追加した KG は 1663 nodes / 1691 edges です。
* Phase1 では，225 件の検証対象 item を生成し，KG-RAG によって 147 件の strong memory，58 件の weak memory，20 件の excluded memory に分類しています。
* Phase2 では，検証済み memory を用いて，後半部分の章構成，章タイトル，main events，continuation detail candidates，related memory ids などを含む構造化アウトラインを生成します。
* Phase2 の A/B/C 実験条件として，A は Story Bible のみ，B は Story Bible + strong memory，C は Story Bible + strong memory + weak memory を用います。
* Phase3 では，Phase2 C 条件で生成された章単位アウトラインに基づいて chapter package を構築し，prompt 構築，本文生成，`story_state` 更新，次章用 prepared input の生成までを行います。
* 現在のリポジトリには `ch_01_prompt.txt` と `ch_02_prompt.txt` が含まれていますが，`phase3/outputs/` 以下の正式な本文生成結果は GitHub には含めていません。

なお，`N1842LM/`，FAISS index，embedding `.npy`，Phase2 `outputs/`，Phase3 の本文生成 `outputs/` は，原文データまたは生成物として扱うため，通常 GitHub にはコミットしません。完全に再現する場合は，後述する実行手順に従って各段階の出力を再生成する必要があります。

### 3.1 Phase0: 原文から基礎データを構築する

Phase0 では，前半部分の物語原文を，後続の実験で使用できる構造化データに変換します。

主な処理は以下の通りです。

1. `N1842LM/novel_full.json` から原文を読み込み，episode-level chunk に分割します。
2. LLM を用いて，chunk から人物，組織，用語，関係，事件，世界設定上の制約，未解決の言及などを抽出し，Story Bible を作成します。
3. Story Bible に対して alias 統合や必要な手動修正を行い，最終版を `story_bible_phase0_A_ver.json` として保存します。
4. Story Bible から基礎 Knowledge Graph を構築します。
5. 原文をさらに paragraph chunk に分割し，Japanese BERT によって embedding を作成し，FAISS index を構築します。
6. paragraph chunk を KG のノードとして追加し，`mentions` などの edge を構築して，Phase1 の KG-RAG 検索で利用できるようにします。

### 3.2 Phase1: 検証可能な memory を構築する

Phase1 では，Story Bible 内の情報を，検索可能・検証可能で，Phase2 のアウトライン生成に利用できる memory へ変換します。

主な処理は以下の通りです。

1. Story Bible の evidence から claim source を抽出します。
2. LLM を用いて source を段階的に claim，candidate，item へ絞り込みます。
3. 各 item に対して，関連する原文 chunk を検索します。
4. 検索結果から evidence を抽出し，その item が原文によって支持されているかを判定します。
5. KG-RAG ルートでは，FAISS による意味検索に加えて，KG 内の mention / context 情報も利用します。
6. 最終的に item を strong memory，weak memory，excluded memory に分類し，Phase2 の入力として使用します。

### 3.3 Phase2: 後半部分の構造化アウトラインを生成する

Phase2 では，検証済み memory を用いて，後半部分の story outline を構造化形式で生成し，入力条件の違いによるアウトラインの差分を比較します。

実験条件は以下の三種類です。

* Experiment A: Story Bible only
* Experiment B: Story Bible + KG-RAG strong memory
* Experiment C: Story Bible + KG-RAG strong memory + KG-RAG weak memory

Phase2 の出力には，章タイトル，章ごとの目的，main events，continuation detail candidates，related memory ids などを含めます。`main_events` は後半部分の主線を構成するイベントであり，主に strong memory を根拠として生成します。一方，weak memory は必要に応じて補助的な detail candidates として利用し，主線イベントを単独で駆動しないように制御します。

`unresolved_mentions` は，現段階では正式な伏線回収評価の対象とはせず，まず内容整合性，人物関係，事件因果，世界設定の継続性を優先して評価します。

生成後は，count-based evaluation と semantic evaluation によって，memory の使用状況，weak memory の使用位置，schema への適合性，意味的一貫性を確認します。

### 3.4 Phase3: 章単位アウトラインに基づいて本文を生成する

Phase3 では，Phase2 C 条件で生成された章単位アウトラインを入力として，各章の本文生成に必要な chapter package と prompt を構築します。

主な処理は以下の通りです。

1. Phase2 C の outline を読み込みます。
2. 各章に対して chapter package を構築します。
3. 各章に対して，`related_memory_ids` に基づいて strong / weak memory を対応付けます。
4. `package_settings` は `unlimited` をサポートしているため，現在は各章の memory 数や Story Bible 項目数を固定上限で切り詰めません。
5. keyword-overlap fallback は無効化しており，memory は主に outline 内に明示された ID に基づいて選択されます。
6. Story Bible 全体を保持しつつ，各章に関連する chapter-matched constraints も付与します。
7. unresolved context は global pool に保持し，任意の補助情報としてのみ扱います。事件順序や主線を強制的に変更するためには使用しません。
8. 各章に対して prompt を構築します。`ch_01` では initial story_state を使用し，`ch_02` 以降では前章生成後の story_state を参照します。
9. LLM を呼び出し，JSON 形式で本文を生成します。出力には `generated_text`，使用情報，章要約，人物状態更新，open threads，self_check などを含めます。
10. 各章の生成後，`story_state_after_ch_XX.json` を更新し，次章の生成に引き継ぎます。

## 4. Directory Structure

本リポジトリの主要なディレクトリ構成は以下の通りです。

```text
.
├── phase0/
├── phase1/
├── phase2/
├── phase3/
├── .gitignore
└── README.md
```

### `phase0/`

前半部分の原文から Story Bible，Knowledge Graph，paragraph chunk，embedding，FAISS index を構築するためのコードを置いています。

主なスクリプトは以下の通りです。

* `build_phase0_chunks.py`: `N1842LM/novel_full.json` から episode-level chunk を生成します。
* `phase0_story_bible_extractor.py`: LLM を用いて chunk から Story Bible を抽出します。
* `alias_merge.py`: alias 候補の生成と alias map の適用を行います。
* `build_phase0_kg.py`: 最終版 Story Bible から基礎 KG を構築します。
* `build_phase0_paragraph_chunks.py`: episode chunk を paragraph chunk に分割します。
* `embed_phase0_paragraph_chunks.py`: `cl-tohoku/bert-base-japanese-v3` を用いて paragraph embedding を生成します。
* `build_phase0_faiss.py`: embedding から FAISS index を構築します。
* `build_kg_with_chunks.py`: chunk node と mention edge を KG に追加します。
* `phase0_visualize/`: KG や retrieval を確認するための可視化・デバッグ用スクリプトです。

### `phase1/`

検証可能な item を生成し，Phase2 で利用する memory を構築する段階です。

主なディレクトリは以下の通りです。

* `phase1_claim/`: Story Bible evidence から claim source と claim を生成します。
* `phase1_item/`: claim から Phase1 item を生成します。
* `phase1_single_process/`: 通常の FAISS RAG ルートです。retrieve / extract / select を含みます。
* `phase1_kg_assisted/`: KG を補助情報として用いる実験ルートです。
* `phase1_kg_rag/`: 現在の主ルートです。FAISS と KG retrieval を組み合わせ，strong / weak / excluded memory を生成します。
* `paths.py`: 旧 single-process ルートで使用していたパス設定です。

### `phase2/`

後半部分の構造化アウトライン prompt の構築，アウトライン生成，評価を行います。

主なスクリプトは以下の通りです。

* `phase2_config.py`: 入力ファイル，出力ディレクトリ，モデル名，A/B/C 実験条件を定義します。
* `phase2_check_inputs.py`: Story Bible と Phase1 memory の入力がそろっているかを確認します。
* `phase2_prompt_builder.py`: A/B/C 実験用 prompt を生成し，strong memory と weak memory の利用ルールを明示します。
* `phase2_outline_generation.py`: OpenAI API を呼び出して outline を生成し，schema と実験ルールを検証します。
* `phase2_eval_count.py`: memory の使用数，weak memory の使用位置，禁止フィールドの有無などを集計します。
* `phase2_eval_semantic.py`: 意味的一貫性を評価します。
* `unresolved_process/`: Story Bible 内の未解決言及を抽出し，Phase3 用の補助 context として準備します。

### `phase3/`

Phase2 C の章単位アウトラインを，順次本文生成の流れへ変換します。

主なスクリプトとディレクトリは以下の通りです。

* `config/phase3_config_C.json`: Phase3 C 条件の入力，出力，package，generation 設定を定義します。現在の `package_settings` では `unlimited` を使用しています。
* `scripts/phase3_build_inputs.py`: すべての chapter package を構築し，`phase3_C_chapter_packages.json` を出力します。
* `scripts/phase3_prompt_builder.py`: 指定した `chapter_id` に対する prompt を構築します。前章の `story_state` を渡すこともできます。
* `scripts/phase3_generate.py`: OpenAI API を呼び出して単一章の本文 JSON を生成し，出力を検証し，story_state と統合結果を更新します。
* `scripts/phase3_prepare_next_input.py`: 最新の story_state に基づいて，次章用 prepared input を準備します。
* `scripts/phase3_run_from_prepared_input.py`: prepared input から，「prompt 構築 → 本文生成 → 出力確認 → 次章の準備」を自動実行します。
* `inputs/`: 生成済みの chapter package と build summary を置いています。
* `prompts/`: 生成済みの chapter prompt を置いています。現在は `ch_01_prompt.txt` と `ch_02_prompt.txt` が含まれています。

## 5. Main Features

本リポジトリの主な機能は以下の通りです。

* 原文 JSON から Story Bible を自動構築します。
* evidence 付きの人物，組織，用語，関係，事件，世界設定を管理します。
* Story Bible から Knowledge Graph を構築します。
* Japanese BERT + FAISS による paragraph-level retrieval を行います。
* KG mention edge を用いて検索を補強し，KG-RAG を構成します。
* LLM structured output によって claim / candidate / item を段階的に選別します。
* 検索された evidence に基づき，item が原文によって支持されているかを判定します。
* memory を strong，weak，excluded に分類します。
* Story Bible only，strong memory，strong + weak memory の 3 条件でアウトライン生成実験を行います。
* Phase2 の構造化アウトライン schema validation を行います。
* weak memory を continuation detail のみに制限し，main events を駆動させないようにします。
* 未解決言及を Phase3 用の任意補助 context として分離管理します。
* Phase3 で chapter package と prompt を構築し，章単位アウトラインに基づいて本文生成を行います。
* 各章の生成後に story_state を更新し，次章の生成に引き継ぎます。

## 6. Requirements and How to Run

### 6.1 Environment Requirements

Python 3.10 以上を推奨します。

PowerShell では，以下のように仮想環境を作成し，必要なライブラリをインストールします。

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install openai numpy faiss-cpu torch transformers fugashi unidic-lite
```

OpenAI API を使用するスクリプトでは，`OPENAI_API_KEY` を設定する必要があります。

```powershell
$env:OPENAI_API_KEY="your_api_key"
```

カスタムエンドポイントやプロキシを使用する場合は，必要に応じて `OPENAI_BASE_URL` も設定します。モデル名は主に各スクリプト内，`phase2/phase2_config.py`，`phase3/config/phase3_config_C.json` に記述されており，実験環境に応じて変更できます。

### 6.2 Prepare Source Text

原文 JSON をリポジトリのルートディレクトリに配置します。

```text
N1842LM/
└── novel_full.json
```

`N1842LM/` は `.gitignore` に含めているため，通常 GitHub にはコミットしません。

### 6.3 Run Phase0

```powershell
python phase0/build_phase0_chunks.py
python phase0/phase0_story_bible_extractor.py
python phase0/alias_merge.py
python phase0/build_phase0_kg.py
python phase0/build_phase0_paragraph_chunks.py
python phase0/embed_phase0_paragraph_chunks.py
python phase0/build_phase0_faiss.py
python phase0/build_kg_with_chunks.py
```

注意点は以下の通りです。

* `phase0_story_bible_extractor.py` はデフォルトで `story_bible_phase0_A.json` を出力します。
* `build_phase0_kg.py` はデフォルトで `phase0/story_bible_phase0_A_ver.json` を読み込みます。
* そのため，alias 統合や手動修正を行った後，最終版を `story_bible_phase0_A_ver.json` として保存する必要があります。
* FAISS index と `.npy` embedding は生成物であるため，GitHub にはコミットしない方針です。

### 6.4 Generate Phase1 Claims and Items

```powershell
python phase1/phase1_claim/extract_phase1_claim_sources.py
python phase1/phase1_claim/build_phase1_claims_from_sources.py
python phase1/phase1_item/build_phase1_candidates_from_claims.py
python phase1/phase1_item/build_phase1_items_from_candidates.py
```

### 6.5 Run Phase1 KG-RAG Main Route

```powershell
python phase1/phase1_kg_rag/build_kg_retrieval_index.py
python "phase1/phase1_kg_rag/1-1 batch_kg_rag_retrieve.py"
python phase1/phase1_kg_rag/1-2_batch_kg_rag_extract.py
python phase1/phase1_kg_rag/1-3_batch_kg_rag_select.py
python phase1/phase1_kg_rag/build_kg_rag_evidence_set.py
python phase1/phase1_kg_rag/build_kg_rag_verified_memory_set.py
python phase1/phase1_kg_rag/build_kg_rag_verified_memory_for_outline.py
python phase1/phase1_kg_rag/kg_rag_outline_memory.py
```

主な出力は以下です。

* `phase1/phase1_kg_rag/outputs_memory/phase1_kg_rag_verified_memory_set.json`
* `phase1/phase1_kg_rag/phase2_inputs_kg_rag/phase1_kg_rag_outline_memory_required.json`
* `phase1/phase1_kg_rag/phase2_inputs_kg_rag/phase1_kg_rag_outline_memory_non_required.json`

### 6.6 Run Phase2 Outline Generation and Evaluation

```powershell
python phase2/phase2_check_inputs.py
python phase2/phase2_prompt_builder.py
python phase2/phase2_outline_generation.py
python phase2/phase2_eval_count.py
python phase2/phase2_eval_semantic.py
```

Phase2 は `phase2/outputs/` 以下に prompts，outlines，evaluation，logs を生成します。このディレクトリは実験出力として扱い，通常 GitHub にはコミットしません。

### 6.7 Prepare Unresolved Context

```powershell
python phase2/unresolved_process/unresolved_extract_from_story.py
python phase2/unresolved_process/unresolved_retrieve.py
python phase2/unresolved_process/unresolved_extract.py
python phase2/unresolved_process/build_unresolved_phase3_input.py
```

主な出力は以下です。

* `phase2/unresolved_process/unresolved/inputs/unresolved_mentions_raw.json`
* `phase2/unresolved_process/unresolved/retrieval/unresolved_retrieved_chunks.json`
* `phase2/unresolved_process/unresolved/extract/unresolved_extracted_context.json`
* `phase2/unresolved_process/unresolved/phase3_input/unresolved_candidates_for_generation.json`

### 6.8 Build Phase3 Chapter Packages

実行前に，`phase3/config/phase3_config_C.json` 内の `project_root` を確認してください。現在は絶対パスになっているため，別の環境で実行する場合は，その環境のリポジトリパスに修正する必要があります。

```powershell
python phase3/scripts/phase3_build_inputs.py --config phase3/config/phase3_config_C.json
```

主な出力は以下です。

* `phase3/inputs/phase3_C_chapter_packages.json`
* `phase3/inputs/phase3_C_build_summary.json`
* `phase3/inputs/chapter_packages/ch_XX_input.json`

### 6.9 Build and Check the First Chapter Prompt

```powershell
python phase3/scripts/phase3_prompt_builder.py --config phase3/config/phase3_config_C.json --chapter-id ch_01
```

このコマンドは prompt を構築するだけで，LLM は呼び出しません。まず以下の prompt を確認します。

```text
phase3/prompts/chapter_prompts/ch_01_prompt.txt
```

### 6.10 Generate the First Chapter Text

```powershell
python phase3/scripts/phase3_generate.py --config phase3/config/phase3_config_C.json --chapter-id ch_01 --max-output-tokens 5000
```

主な出力は以下です。

* `phase3/outputs/C/run_001/raw_responses/ch_01_raw.txt`
* `phase3/outputs/C/run_001/generated_chapters/ch_01_generated.json`
* `phase3/outputs/C/run_001/generated_chapters/ch_01_validation.json`
* `phase3/outputs/C/run_001/story_state/story_state_after_ch_01.json`
* `phase3/outputs/C/run_001/phase3_C_generated_all.json`
* `phase3/outputs/C/run_001/phase3_C_generation_summary.json`

生成後は，`ch_01_generated.json` と validation ファイルを手動で確認します。内容が妥当であることを確認してから，次の章へ進みます。

### 6.11 Prepare and Run the Next Chapter

`ch_01` 生成後，`ch_02` の入力を準備します。

```powershell
python phase3/scripts/phase3_prepare_next_input.py --config phase3/config/phase3_config_C.json --from-chapter ch_01 --to-chapter ch_02 --story-state phase3/outputs/C/run_001/story_state/story_state_after_ch_01.json
```

その後，prepared input を用いて prompt 構築，本文生成，出力確認，次章の準備を自動実行できます。

```powershell
python phase3/scripts/phase3_run_from_prepared_input.py --config phase3/config/phase3_config_C.json --input phase3/outputs/C/run_001/prepared_inputs/ch_02_prepared_input.json --max-output-tokens 5000
```

`--input` を指定しない場合，スクリプトは最新の `ch_XX_prepared_input.json` を自動的に使用しようとします。実際に生成を行わずコマンドの流れだけ確認したい場合は，`--dry-run` を付けます。

## 7. Current Scope and Future Work

現在の実装は，Phase0 から Phase3 までを主な対象としています。具体的には，Story Bible と Knowledge Graph の構築，KG-RAG による evidence retrieval と memory construction，outline generation，および章単位アウトラインに基づく順次本文生成までを実装しています。

一方で，研究計画全体で予定している Phase4，すなわち RLAIF（Reinforcement Learning from AI Feedback）および DPO（Direct Preference Optimization）を用いた文体アライメントは，現時点ではまだ実施していません。

そのため，本リポジトリの現在の主な評価対象は，作者文体の最適化ではなく，外部記憶，KG-RAG，verified memory，outline generation，chapter generation に基づく内容整合性の維持です。今後の課題として，生成された本文に対して RLAIF / DPO を適用し，作者文体への適合性を改善する予定です。
