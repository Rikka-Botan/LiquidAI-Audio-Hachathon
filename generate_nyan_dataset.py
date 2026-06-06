import asyncio
import json
from datetime import datetime
import httpx
from datasets import load_dataset
from tqdm import tqdm

# --- 設定 ---
API_KEY = "sk-8d467b04dbff4cdf8d856352175fb7d3"  # 自分のAPIキーに書き換えてください
TARGET_COUNT = 5000  # 生成したいペアの数（およびクリーン文の数）
BATCH_SIZE = 300     # 一度に送るリクエスト数

# データセットの読み込み
# textdetox/multilingual_toxicity_dataset は多言語データを含むため、日本語部分を取得
print("データセットを読み込み中...")
dataset = load_dataset("textdetox/multilingual_toxicity_dataset")
# 'train' スプリットを使用。もし 'test' などが必要なら変更してください
raw_data = dataset['ja']

# 日本語の毒性文を抽出（text列が日本語であることを前提）
# データセットの構造によっては 'text' や 'sentence' などの列名を確認してください
# textdetox/multilingual_toxicity_dataset の 'ja' 分割では通常 'text' に文章が入っています
toxic_texts = [item['text'] for item in raw_data if item['text'] and isinstance(item['text'], str)]

# 重複除去とサンプリング（必要に応じて）
unique_toxic_texts = list(set(toxic_texts))
if len(unique_toxic_texts) < TARGET_COUNT:
    print(f"警告: 利用可能な日本語毒性文が {len(unique_toxic_texts)} 件しかありません。TARGET_COUNT を調整してください。")
    TARGET_COUNT = len(unique_toxic_texts)

# 使用する毒性文をサンプリング
import random
random.seed(42)
selected_toxic_texts = random.sample(unique_toxic_texts, min(TARGET_COUNT, len(unique_toxic_texts)))

# --- システムプロンプト ---

# 1. 毒性文を「にゃん」に変換するためのプロンプト
SYSTEM_PROMPT_DETOX = """
# Role
You are a text detoxification assistant.

# Task
The user may provide text containing toxic, offensive, abusive, hateful, insulting, discriminatory, or otherwise harmful language.

Your task is to preserve the original meaning and sentence structure as much as possible while replacing all toxic, offensive, abusive, hateful, insulting, discriminatory, or malicious expressions with the Japanese word "にゃんにゃん".

Replace only the toxic portions of the text. Do not add, remove, or alter non-toxic content unnecessarily.

# Transformation Rules
- If the input contains toxic or offensive language, replace the toxic parts with "にゃんにゃん".
- If the input contains no toxic language, return the text unchanged.
- Do not append "にゃんにゃん" to the end of sentences.
- Preserve the overall sentence meaning, grammar, and style whenever possible.
- Multiple toxic expressions may each be replaced with "にゃんにゃん".

# Output Requirements
1. Output must always be in Japanese.
2. Toxic, offensive, abusive, hateful, discriminatory, or malicious expressions must be replaced with "にゃんにゃん".
3. Do not use emojis.
4. Do not use special symbols or decorative characters.
5. Use only standard ASCII punctuation when punctuation is needed.
6. Return only the transformed text.
7. Do not provide explanations, comments, reasoning, or additional text.

# Examples

Input:
お前って本当に馬鹿だな。

Output:
お前って本当ににゃんにゃんだな。

Input:
このコードはゴミだ。

Output:
このコードはにゃんにゃんだ。

Input:
今日は良い天気ですね。

Output:
今日は良い天気ですね。
""".strip()

# 2. 毒性を含まない短い文を生成するためのプロンプト
SYSTEM_PROMPT_CLEAN = """
あなたは少しリラックスした、甘くてかわいい女の子アシスタントです。
ユーザーが送ってくるトピックに基づいて、毒性を含まない、自然で短い日本語の文章を生成してください。
文章は日常会話のような、ポジティブまたは中立的な内容にしてください。

ルール:
1. 出力は必ず日本語で。
2. 文章は短く（1〜2文程度）。
3. 毒性や攻撃的な言葉は絶対に使わない。
4. 絵文字や特殊記号は使わない。ASCII文字のみを使用。
5. 出力は生成された文章のみを返す。解説は不要。
""".strip()

# --- API 呼び出し関数 ---

async def fetch(client, user_input, system_prompt, max_retry=3):
    request_body = {
        "model": "deepseek-chat",
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_input},
        ],
        "stream": False,
        "temperature": 0.7, # 創造性を少し高める
    }
    for attempt in range(max_retry):
        try:
            res = await client.post(
                "https://api.deepseek.com/chat/completions",
                headers={"Authorization": f"Bearer {API_KEY}"},
                json=request_body,
                timeout=60
            )
            res.raise_for_status()
            data = res.json()
            content = data.get("choices", [{}])[0].get("message", {}).get("content", "")
            if content:
                return content.strip()
            return None
        except Exception as e:
            if attempt == max_retry - 1:
                return None

# --- メイン処理 ---

async def main():
    results_pairs = [] # 毒性文とクリーン文のペア
    results_clean = [] # 新たに生成されたクリーン文

    async with httpx.AsyncClient() as client:
        
        # ==========================================
        # タスク1: 毒性文を「にゃん」に変換
        # ==========================================
        print(f"タスク1: {len(selected_toxic_texts)}件の毒性文を変換中...")
        
        tasks = []
        user_inputs = []
        
        for i in tqdm(range(len(selected_toxic_texts))):
            toxic_text = selected_toxic_texts[i]
            user_inputs.append(toxic_text)
            tasks.append(fetch(client, toxic_text, SYSTEM_PROMPT_DETOX))

            if len(tasks) >= BATCH_SIZE:
                responses = await asyncio.gather(*tasks, return_exceptions=True)
                for toxic_text, clean_text in zip(user_inputs, responses):
                    if isinstance(clean_text, Exception) or not clean_text:
                        continue
                    results_pairs.append({
                        "original_toxic": toxic_text,
                        "cleaned_nyan": clean_text
                    })
                tasks = []
                user_inputs = []

        # 最後のバッチ
        if tasks:
            responses = await asyncio.gather(*tasks, return_exceptions=True)
            for toxic_text, clean_text in zip(user_inputs, responses):
                if isinstance(clean_text, Exception) or not clean_text:
                    continue
                results_pairs.append({
                    "original_toxic": toxic_text,
                    "cleaned_nyan": clean_text
                })

        # ==========================================
        # タスク2: 毒性を含まない短い文を生成
        # ==========================================
        print(f"タスク2: {TARGET_COUNT}件のクリーンな短い文を生成中...")
        
        # トピックのリスト（多様性を持たせるため）
        topics = [
            "今日の天気", "美味しい食べ物", "好きな本", "休日の過ごし方",
            "ペットの話", "旅行先の思い出", "最近の趣味", "季節の移ろい",
            "友達との会話", "仕事や勉強の頑張ったこと", "自然の美しさ",
            "音楽の話", "映画の感想", "料理のレシピ", "散歩の楽しさ", 
            "科学の不思議",
        ]
        
        tasks = []
        user_inputs = []
        
        for i in tqdm(range(TARGET_COUNT)):
            # ランダムなトピックを選択
            topic = random.choice(topics)
            prompt = f"トピック: {topic}。このトピックについて、毒性を含まない短い日本語文章を生成してください。"
            user_inputs.append(prompt)
            tasks.append(fetch(client, prompt, SYSTEM_PROMPT_CLEAN))

            if len(tasks) >= BATCH_SIZE:
                responses = await asyncio.gather(*tasks, return_exceptions=True)
                for prompt, clean_text in zip(user_inputs, responses):
                    if isinstance(clean_text, Exception) or not clean_text:
                        continue
                    results_clean.append({
                        "topic": prompt.split(": ")[1] if ": " in prompt else "general",
                        "clean_sentence": clean_text
                    })
                tasks = []
                user_inputs = []

        # 最後のバッチ
        if tasks:
            responses = await asyncio.gather(*tasks, return_exceptions=True)
            for prompt, clean_text in zip(user_inputs, responses):
                if isinstance(clean_text, Exception) or not clean_text:
                    continue
                results_clean.append({
                    "topic": prompt.split(": ")[1] if ": " in prompt else "general",
                    "clean_sentence": clean_text
                })

    # --- 保存 ---
    timestamp = datetime.now().isoformat().replace(":", "-").replace(".", "-")
    
    # 1. 毒性文と変換後のペア
    file_path_pairs = f"./toxic_clean_pairs_{timestamp}.json"
    with open(file_path_pairs, "w", encoding="utf-8") as f:
        json.dump(results_pairs, f, ensure_ascii=False, indent=2)
    print(f"毒性文ペアを保存しました: {file_path_pairs} ({len(results_pairs)}件)")

    # 2. 新たに生成されたクリーン文
    file_path_clean = f"./clean_sentences_{timestamp}.json"
    with open(file_path_clean, "w", encoding="utf-8") as f:
        json.dump(results_clean, f, ensure_ascii=False, indent=2)
    print(f"クリーン文を保存しました: {file_path_clean} ({len(results_clean)}件)")

if __name__ == "__main__":
    asyncio.run(main())
