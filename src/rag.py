import numpy as np
import ollama

# 1. การตั้งค่าโมเดลและพารามิเตอร์
EMBED_MODEL = "embeddinggemma:latest"  # โมเดล "บรรณารักษ์" แปลงข้อความเป็น Vector
LLM_MODEL = "gemma:2b"  # โมเดล "นักเขียน" อ่านโพยแล้วสรุปคำตอบ
TOP_K = 5  # ดึงข้อมูลที่ใกล้เคียงที่สุดกี่อันดับแรก ปรับเอง
THRESHOLD = 0.40  # เกณฑ์ความมั่นใจขั้นต่ำ (ถ้าต่ำกว่านี้ถือว่าคำถามไม่ชัดเจน) ปรับเอง


def get_embedding(text):
  """แปลงข้อความให้กลายเป็นชุดตัวเลข (Vector)"""
  res = ollama.embeddings(model=EMBED_MODEL, prompt=text)
  return np.array(res["embedding"])


def cosine_similarity(vec_a, vec_b):
  """คำนวณความใกล้เคียงเชิงมุมระหว่าง Vector 2 ตัว (ยิ่งใกล้ 1.0 ยิ่งคล้าย)"""
  return np.dot(vec_a, vec_b) / (np.linalg.norm(vec_a) * np.linalg.norm(vec_b))


# 2. โหลดคลังความรู้ (Knowledge Base) และแปลงทุกบรรทัดเป็น Vector
print("กำลังโหลดและสร้างฐานข้อมูล Vector...")
with open("data/knowledge.txt", "r", encoding="utf-8") as f:
  chunks = [line.strip() for line in f if line.strip()]

chunk_vectors = [get_embedding(c) for c in chunks]
print(f"พร้อมใช้งาน! โหลดคลังความรู้ทั้งหมด {len(chunks)} รายการ\n")

# 3. ลูปรับคำถามจากผู้ใช้
while True:
  question = input("ถามคำถาม (พิมพ์ 'exit' เพื่อออก): ")
  if question.lower() == "exit":
    break

  # --- [R] Retrieval: ค้นหาข้อมูลที่ความหมายใกล้เคียงที่สุด ---
  q_vec = get_embedding(question)

  scores = []
  for i, c_vec in enumerate(chunk_vectors):
    sim = cosine_similarity(q_vec, c_vec)
    scores.append((sim, chunks[i]))

  # เรียงลำดับจากคะแนนมากไปน้อย แล้วตัดเอาแค่ TOP_K อันดับแรก
  scores.sort(key=lambda x: x[0], reverse=True)
  top_results = scores[:TOP_K]

  # แสดงผลลัพธ์จาก Semantic Search ให้เห็นก่อนส่งเข้า LLM
  print("\n--- ผลลัพธ์จาก Semantic Search (Top-K) ---")
  context_lines = []
  for sim, text in top_results:
    print(f"  [{sim:.4f}] {text}")
    context_lines.append(f"- {text}")

  context = "\n".join(context_lines)

  # ด่านคัดกรองความมั่นใจ (Confidence Threshold)
  if top_results[0][0] < THRESHOLD:
    print("\n--- คำตอบจาก AI (LLM) ---")
    print("คำถามไม่ชัดเจนหรือข้อมูลไม่เพียงพอ กรุณาระบุรายละเอียดเพิ่มเติมครับ")
    print("-" * 50 + "\n")
    continue

  # --- [A] Augment: นำข้อมูลที่ค้นได้มายัดใส่ Prompt บรรทัดนี้ต้องปรับเอง --- 
  prompt = f"""คุณคือผู้ช่วยตอบคำถาม จงนำ "ข้อมูลอ้างอิง" ด้านล่างมาตอบคำถามผู้ใช้ให้เข้าใจง่ายและตรงประเด็นที่สุด (สามารถเชื่อมโยงคำที่ความหมายใกล้เคียงกันได้ เช่น โรงเรียน/มหาวิทยาลัย, นักเรียน/นักศึกษา) ห้ามแต่งข้อมูลอื่นที่ไม่มีอยู่จริง

ข้อมูลอ้างอิง:
{context}

คำถาม: {question}
คำตอบ:"""

  # --- [G] Generation: ส่งให้ LLM สรุปคำตอบ ---
  print("\n--- คำตอบจาก AI (LLM) ---")
  response = ollama.generate(model=LLM_MODEL, prompt=prompt)
  print(response["response"].strip())
  print("-" * 50 + "\n")