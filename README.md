# Plagarism-detection
import os, io, re
import pdfplumber
import torch
import numpy as np
from PIL import Image
import pytesseract
from sentence_transformers import SentenceTransformer, util
from transformers import AutoTokenizer, AutoModel
from sklearn.metrics.pairwise import cosine_similarity
import torchvision.models as models
import torchvision.transforms as transforms
import pytesseract
pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
print("Loading Models...")
text_model = SentenceTransformer("all-MiniLM-L6-v2")
code_tokenizer = AutoTokenizer.from_pretrained("microsoft/codebert-base")
code_model = AutoModel.from_pretrained("microsoft/codebert-base")
resnet = models.resnet50(pretrained=True)
resnet = torch.nn.Sequential(*list(resnet.children())[:-1])
resnet.eval()
print("All Models Loaded Successfully!\n")
def clean_line(line):
line = line.lower()
line = re.sub(r'\s+', ' ', line)
return line.strip()
def detect_type(text):
if (
re.search(r'\b(def|class|import|for|while|if|else|return|print)\b', text) or
re.search(r'[{}();<>==]', text)
):
return "CODE"
return "TEXT"
def extract_content(pdf_path, base_folder):
pdf_name = os.path.splitext(os.path.basename(pdf_path))[0]
pdf_folder = os.path.join(base_folder, pdf_name)
text_dir = os.path.join(pdf_folder)
image_dir = os.path.join(pdf_folder, "images")
os.makedirs(text_dir, exist_ok=True)
os.makedirs(image_dir, exist_ok=True)
text_lines, code_lines, images = [], [], []
with pdfplumber.open(pdf_path) as pdf:
for page_no, page in enumerate(pdf.pages):
# --- Extract images ---
for idx, img in enumerate(page.images):
try:
raw = img['stream'].get_data()
im = Image.open(io.BytesIO(raw)).convert("RGB")
img_name = f"page{page_no}_img{idx}.png"
im.save(os.path.join(image_dir, img_name))
images.append(img_name)
except:
pass
lines = page.extract_text().split("\n") if page.extract_text() else []
page_image = page.to_image(resolution=400).original
ocr_text = pytesseract.image_to_string(page_image, config='--oem 3 --psm 6')
ocr_lines = [line.strip() for line in ocr_text.split("\n") if line.strip()]
all_lines = list(set(lines + ocr_lines))
for line in all_lines:
line = line.strip()
if not line:
continue
content_type = detect_type(line)
if content_type == "CODE":
code_lines.append(clean_line(line))
else:
text_lines.append(clean_line(line))
with open(os.path.join(text_dir, "text.txt"), "w", encoding="utf-8") as f:
f.write("\n".join(text_lines))
with open(os.path.join(text_dir, "code.txt"), "w", encoding="utf-8") as f:
f.write("\n".join(code_lines))
print(f"Extraction completed for '{pdf_name}'")
print(f"Text lines: {len(text_lines)}, Code lines: {len(code_lines)}, Images:
{len(images)}\n")
return text_lines, code_lines, images
def text_similarity(t1, t2):
if not t1 or not t2:
return 0.0
e1 = text_model.encode(t1, convert_to_tensor=True)
e2 = text_model.encode(t2, convert_to_tensor=True)
semantic = util.cos_sim(e1, e2).max(dim=1).values.mean().item()
return round(semantic * 100, 2)
def normalize_variables(code_lines):
normalized = []
var_map = {}
counter = 1
keywords = {"def","return","if","for","while","class","import","print"}
for line in code_lines:
tokens = re.findall(r'\b[a-zA-Z_]\w*\b', line)
for t in tokens:
if t not in keywords:
if t not in var_map:
var_map[t] = f"var{counter}"
counter += 1
for k,v in var_map.items():
line = re.sub(r'\b'+k+r'\b', v, line)
normalized.append(line)
return normalized
def code_similarity(c1, c2):
if not c1 or not c2:
return 0.0
exact_matches = len(set(c1) & set(c2))
exact_score = exact_matches / max(len(set(c1+c2)),1)
tokens1 = set(" ".join(c1).split())
tokens2 = set(" ".join(c2).split())
token_score = len(tokens1 & tokens2) / max(len(tokens1 | tokens2),1)
keywords = ["def","for","while","if","return","class","import"]
struct1 = [sum(k in line for line in c1) for k in keywords]
struct2 = [sum(k in line for line in c2) for k in keywords]
struct_score = 1 - (sum(abs(a-b) for a,b in zip(struct1,struct2)) /
max(sum(struct1)+sum(struct2),1))
norm1 = normalize_variables(c1)
norm2 = normalize_variables(c2)
text1 = "\n".join(norm1)
text2 = "\n".join(norm2)
inp1 = code_tokenizer(text1, return_tensors="pt", truncation=True, max_length=512)
inp2 = code_tokenizer(text2, return_tensors="pt", truncation=True, max_length=512)
with torch.no_grad():
emb1 = code_model(**inp1).last_hidden_state.mean(dim=1).numpy()
emb2 = code_model(**inp2).last_hidden_state.mean(dim=1).numpy()
bert_score = cosine_similarity(emb1, emb2)[0][0]
final_score = 0.4*bert_score + 0.3*token_score + 0.2*struct_score + 0.1*exact_score
return round(final_score*100, 2)
def image_similarity(imgs1, imgs2, dir1, dir2, threshold=0.80):
if not imgs1 or not imgs2:
return 0.0, []
transform = transforms.Compose([
transforms.Resize((224, 224)),
transforms.ToTensor(),
transforms.Normalize(mean=[0.485, 0.456, 0.406],
std=[0.229, 0.224, 0.225])
])
def get_embedding(image_path):
try:
img = Image.open(image_path).convert("RGB")
img = transform(img).unsqueeze(0)
with torch.no_grad():
emb = resnet(img).flatten()
emb = emb / emb.norm()
return emb.numpy()
except:
return None
emb1_list, names1 = [], []
for i in imgs1:
emb = get_embedding(os.path.join(dir1, "images", i))
if emb is not None:
emb1_list.append(emb)
names1.append(i)
emb2_list, names2 = [], []
for j in imgs2:
emb = get_embedding(os.path.join(dir2, "images", j))
if emb is not None:
emb2_list.append(emb)
names2.append(j)
if not emb1_list or not emb2_list:
return 0.0, []
emb1_matrix = np.stack(emb1_list)
emb2_matrix = np.stack(emb2_list)
sim_matrix = np.dot(emb1_matrix, emb2_matrix.T)
avg_similarity = round(sim_matrix.mean()*100, 2)
matched_pairs = []
for i_idx, i_name in enumerate(names1):
j_idx = sim_matrix[i_idx].argmax()
sim_score = sim_matrix[i_idx, j_idx]
if sim_score >= threshold:
matched_pairs.append((i_name, names2[j_idx], round(sim_score*100,2)))
return avg_similarity, matched_pairs
def check_plagiarism(upload_pdf, dataset_dir, extract_base="extracted"):
report = []
report.append("===== PDF COMPARISON REPORT =====\n")
report.append(f"Input File: {upload_pdf}\n")
t1, c1, i1 = extract_content(upload_pdf, extract_base)
for file in sorted(os.listdir(dataset_dir)):
if not file.endswith(".pdf"):
continue
path = os.path.join(dataset_dir, file)
t2, c2, i2 = extract_content(path, extract_base)
matched_text = list(set(t1) & set(t2))
matched_code = list(set(c1) & set(c2))
ims, matched_images = image_similarity(
i1, i2,
os.path.join(extract_base, os.path.splitext(os.path.basename(upload_pdf))[0]),
os.path.join(extract_base, os.path.splitext(file)[0]),
threshold=0.80
)
ts = text_similarity(t1, t2)
cs = code_similarity(c1, c2)
overall = round((0.5*ts + 0.3*cs + 0.2*ims),2)
plagiarised = "YES" if overall >= 30 else "NO"
report.append("\n ")
report.append(f"Compared With: {file}")
report.append(f"Text Similarity : {ts}%")
report.append(f"Code Similarity : {cs}%")
report.append(f"Image Similarity : {ims}%")
report.append(f"Overall Similarity: {overall}%")
report.append(f"Plagiarised : {plagiarised}")
if matched_text:
report.append("\nMatched Text Lines:")
for line in matched_text:
report.append(line)
if matched_code:
report.append("\nMatched Code Lines:")
for line in matched_code:
report.append(line)
if matched_images:
report.append("\nMatched Images (Above 80% Similar):")
for i,j,score in matched_images:
report.append(f"{i} == {j} ({score}%)")
print(f"Compared With: {file}")
print(f"Text Similarity : {ts}%")
print(f"Code Similarity : {cs}%")
print(f"Image Similarity : {ims}%")
print(f"Overall Similarity: {overall}%")
print(f"Plagiarised : {plagiarised}\n")
with open("comparison_report.txt","w",encoding="utf-8") as f:
for line in report:
f.write(line+"\n")
print("Full report saved as: comparison_report.txt")
