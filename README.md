# TrueCheck AI — ระบบตรวจจับข่าวปลอมภาษาไทย (Thai Fake News Detection)

TrueCheck AI เป็นระบบตรวจสอบและวิเคราะห์ข่าวภาษาไทยว่ามีแนวโน้มเป็น **ข่าวจริง** หรือ **ข่าวปลอม** โดยใช้โมเดล Graph Convolutional Network (GCN) ร่วมกับ Embedding จาก WangchanBERTa และ K-Nearest Neighbors ในการสร้างกราฟความสัมพันธ์ของข่าว

ระบบประกอบด้วย 2 ส่วนหลักที่ทำงานร่วมกัน:
- **Backend API** — สร้างด้วย FastAPI ทำหน้าที่รับข้อความ/URL ข่าว แล้วประมวลผลผ่านโมเดล AI เพื่อทำนายผล
- **Frontend Web App** — สร้างด้วย Streamlit เป็นหน้าเว็บให้ผู้ใช้งานกรอกข่าว ดูผลการวิเคราะห์ จัดการบัญชีผู้ใช้ และดูแดชบอร์ดสถิติ

เอกสารนี้ครอบคลุมขั้นตอน **การติดตั้งและการใช้งานโปรเจค** ตั้งแต่การเตรียมเครื่องมือ การตั้งค่า Credentials ไปจนถึงการรันระบบจริง

---

## สารบัญ

1. [ภาพรวมโครงสร้างโปรเจค](#1-ภาพรวมโครงสร้างโปรเจค)
2. [สิ่งที่ต้องเตรียมก่อนติดตั้ง (Prerequisites)](#2-สิ่งที่ต้องเตรียมก่อนติดตั้ง-prerequisites)
3. [ขั้นตอนการติดตั้งโปรเจค](#3-ขั้นตอนการติดตั้งโปรเจค)
4. [การตั้งค่า Environment Variables / Credentials](#4-การตั้งค่า-environment-variables--credentials)
5. [วิธีขอ Credentials จากแต่ละบริการ](#5-วิธีขอ-credentials-จากแต่ละบริการ)
6. [การรันระบบ](#6-การรันระบบ)
7. [คู่มือการใช้งานเบื้องต้น](#7-คู่มือการใช้งานเบื้องต้น)
8. [การพัฒนาโมเดลต่อ (Jupyter Notebooks)](#8-การพัฒนาโมเดลต่อ-jupyter-notebooks)
9. [การทดสอบระบบ](#9-การทดสอบระบบ)
10. [การแก้ปัญหาเบื้องต้น (Troubleshooting)](#10-การแก้ปัญหาเบื้องต้น-troubleshooting)

---

## 1. ภาพรวมโครงสร้างโปรเจค

ไฟล์และโฟลเดอร์สำคัญในโปรเจค:

| ไฟล์/โฟลเดอร์ | หน้าที่ |
|---|---|
| `api.py` | FastAPI backend — endpoint `/` และ `/predict` สำหรับทำนายข่าว |
| `frontend.py` | Streamlit frontend — หน้าเว็บหลักสำหรับผู้ใช้งาน |
| `ai_engine.py` | Pipeline หลักของ AI: โหลดโมเดล, จัดหมวดหมู่ข่าว, ทำนายผล |
| `model_def.py` | นิยามโครงสร้างโมเดล GCN (`GCNNet`) |
| `graph_utils.py` | สร้างกราฟความสัมพันธ์ข่าว (star graph) สำหรับ GCN |
| `embed_utils.py` | แปลงข้อความข่าวเป็น embedding ด้วย WangchanBERTa |
| `text_preprocessor.py` | ทำความสะอาด/เตรียมข้อความข่าวก่อนประมวลผล |
| `validators.py` | ตรวจสอบความถูกต้องของข้อมูล input |
| `database_ops.py` | เชื่อมต่อและจัดการฐานข้อมูลผ่าน Supabase |
| `scraper_ops.py` | ดึงเนื้อหาข่าวจาก URL ผ่าน Apify |
| `config.py` | รวมค่า configuration ทั้งหมดของระบบ (โหลดจาก `.env`) |
| `setup.py` | สคริปต์ติดตั้งและตรวจสอบความพร้อมของระบบอัตโนมัติ |
| `diagnose_db.py` | สคริปต์ช่วยวินิจฉัยปัญหาการเชื่อมต่อฐานข้อมูล |
| `best_model.pth` | ไฟล์น้ำหนักโมเดล GCN ที่เทรนไว้แล้ว |
| `artifacts.pkl` | ข้อมูล embedding/artifacts ที่โมเดลต้องใช้ตอนทำนาย |
| `requirements.txt` | รายการ Python packages ที่ต้องติดตั้ง |
| `test/` | เอกสารและเคสทดสอบระบบ |
| `main_progress.ipynb`, `compare.ipynb` | Notebook สำหรับติดตามผลเทรนและเปรียบเทียบโมเดล |

---

## 2. สิ่งที่ต้องเตรียมก่อนติดตั้ง (Prerequisites)

### 2.1 ติดตั้ง Python

โปรเจคนี้พัฒนาและทดสอบบน **Python 3.11** (ดูได้จากไฟล์ `.python-version`) แนะนำให้ใช้เวอร์ชันนี้เพื่อความเข้ากันได้กับ `torch` และไลบรารีที่เกี่ยวข้อง

1. ดาวน์โหลด Python จาก [python.org/downloads](https://www.python.org/downloads/)
2. ระหว่างติดตั้ง ให้ติ๊กเลือก **"Add Python to PATH"**
3. ตรวจสอบเวอร์ชันที่ติดตั้ง:

```bash
python --version
```

### 2.2 เครื่องมืออื่น ๆ ที่แนะนำ

- **Git** สำหรับ clone โปรเจค
- **VS Code** (หรือ IDE ที่ถนัด) พร้อม Python extension
- พื้นที่ดิสก์ว่างเพียงพอ (โมเดล AI และไลบรารี deep learning มีขนาดค่อนข้างใหญ่)

> หมายเหตุ: หากรันบน Linux/Streamlit Cloud ระบบต้องการแพ็กเกจระบบ `build-essential` (ระบุไว้ใน `packages.txt`) เพื่อ compile บางไลบรารี

---

## 3. ขั้นตอนการติดตั้งโปรเจค

### 3.1 Clone โค้ดจาก GitHub

```bash
git clone https://github.com/TtPeeraphat/Project_Thaifakenews.git
cd Project_Thaifakenews
```

### 3.2 สร้าง Virtual Environment (แนะนำ)

การแยก environment ช่วยป้องกันปัญหาไลบรารีชนกับโปรเจคอื่น:

```bash
python -m venv .venv
```

เปิดใช้งาน environment:

```bash
# Windows
.venv\Scripts\activate

# macOS / Linux
source .venv/bin/activate
```

### 3.3 ติดตั้ง Dependencies

โปรเจคนี้ใช้ PyTorch เวอร์ชัน CPU และไลบรารีเสริมของ `torch-geometric` (torch-scatter, torch-sparse ฯลฯ) ซึ่งถูกกำหนด index URL ไว้ในไฟล์ `requirements.txt` แล้ว จึงติดตั้งด้วยคำสั่งเดียวได้เลย:

```bash
pip install -r requirements.txt
```

> ⏳ ขั้นตอนนี้อาจใช้เวลาสักครู่ เนื่องจากมีการดาวน์โหลด `torch`, `transformers` และไลบรารี `torch-geometric` ที่มีขนาดใหญ่

ตรวจสอบว่าติดตั้งครบถ้วนด้วยสคริปต์ setup อัตโนมัติ (ทำหน้าที่ตรวจสอบ package, `.env`, และการเชื่อมต่อฐานข้อมูล):

```bash
python setup.py
```

---

## 4. การตั้งค่า Environment Variables / Credentials

ระบบต้องการ Credentials หลักดังนี้เพื่อให้ทำงานได้ครบทุกฟีเจอร์ (ฐานข้อมูล, โมเดล AI, การดึงข่าวจาก URL, และการส่งอีเมล OTP):

| ตัวแปร | วัตถุประสงค์ |
|---|---|
| `SUPABASE_URL` | URL ของ Supabase project สำหรับเชื่อมต่อฐานข้อมูล |
| `SUPABASE_KEY` | API key (anon public key) สำหรับเชื่อมต่อ Supabase |
| `HF_TOKEN` | Hugging Face token สำหรับโหลดโมเดล WangchanBERTa |
| `APIFY_API_TOKEN` | Token สำหรับดึงเนื้อหาข่าวจาก URL ผ่าน Apify |
| `GMAIL_EMAIL` / `SMTP_USERNAME` | อีเมล Gmail ที่ใช้ส่งรหัส OTP ให้ผู้ใช้งาน |
| `GMAIL_APP_PASSWORD` / `SMTP_PASSWORD` | App Password ของ Gmail (**ไม่ใช่รหัสผ่านบัญชีปกติ**) |

โปรเจคมีไฟล์ตัวอย่างให้อ้างอิงคือ `example env.txt` และ `.streamlit/secrets.toml.example`

### กรณีที่ 1: รันบนเครื่องตัวเอง (Local Development)

สร้างไฟล์ `.env` ไว้ที่ root ของโปรเจค (ใช้ `example env.txt` เป็นต้นแบบ) แล้วกรอกค่าจริง:

```env
SUPABASE_URL="https://xxxxxxxxxxxx.supabase.co"
SUPABASE_KEY="your_supabase_anon_key_here"
HF_TOKEN="hf_xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx"
APIFY_API_TOKEN="apify_api_xxxxxxxxxxxxxxxxxxxxxxxx"
GMAIL_EMAIL="your_email@gmail.com"
GMAIL_APP_PASSWORD="xxxx xxxx xxxx xxxx"
```

> ⚠️ **คำเตือน:** ห้าม commit ไฟล์ `.env` ขึ้น Git เด็ดขาด ให้ตรวจสอบว่าไฟล์ `.gitignore` มีบรรทัด `.env` อยู่แล้วเสมอ

### กรณีที่ 2: Deploy บน Streamlit Cloud

Streamlit Cloud ไม่รองรับไฟล์ `.env` โดยตรง ต้องตั้งค่าผ่าน **Secrets** ในแดชบอร์ดแทน (รูปแบบอ้างอิงจากไฟล์ `.streamlit/secrets.toml.example`):

1. ไปที่ [share.streamlit.io](https://share.streamlit.io) แล้ว Login
2. เลือกแอปที่ต้องการ → คลิกเมนู `⋮` → **Settings**
3. ไปที่แท็บ **Secrets** แล้วกรอกค่าในรูปแบบ TOML:

```toml
SUPABASE_URL = "https://xxxxxxxxxxxx.supabase.co"
SUPABASE_KEY = "your_supabase_anon_key_here"
HF_TOKEN = "hf_xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx"
APIFY_API_TOKEN = "apify_api_xxxxxxxxxxxxxxxxxxxxxxxx"
GMAIL_EMAIL = "your_email@gmail.com"
GMAIL_APP_PASSWORD = "xxxx xxxx xxxx xxxx"
```

4. คลิก **Save** แล้วรอให้แอป restart อัตโนมัติ ระบบจะเข้าถึงค่าเหล่านี้ผ่าน `st.secrets["KEY"]` โดยไม่ต้องแก้โค้ดเพิ่ม

---

## 5. วิธีขอ Credentials จากแต่ละบริการ

**Supabase** (`SUPABASE_URL`, `SUPABASE_KEY`)
1. ไปที่ [supabase.com](https://supabase.com) แล้ว Sign in/Sign up
2. คลิก **New Project** ตั้งชื่อและกำหนด Database password
3. ไปที่ **Project Settings → API** แล้วคัดลอก Project URL และ anon public key

**Hugging Face Token** (`HF_TOKEN`)
1. ไปที่ [Hugging Face Settings → Access Tokens](https://huggingface.co/settings/tokens)
2. คลิก **New token** ตั้งชื่อ (เช่น `truecheckAI`) และเลือก Role เป็น `Read`
3. คลิก **Generate** แล้วคัดลอก token ทันที (จะแสดงให้เห็นเพียงครั้งเดียว)

**Apify API Token** (`APIFY_API_TOKEN`)
1. ไปที่ [Apify Console](https://console.apify.com/account/integrations)
2. คัดลอก Personal API Token

**Gmail App Password** (`GMAIL_APP_PASSWORD`)
1. ไปที่ [Google Account → Security](https://myaccount.google.com/security)
2. เปิดใช้งาน **2-Step Verification** ให้เรียบร้อยก่อน
3. ค้นหาเมนู **App passwords** → ตั้งชื่อแอป (เช่น `TrueCheckAI`) → คลิก **Create**
4. นำรหัส 16 หลักที่ได้ไปใช้เป็น `GMAIL_APP_PASSWORD` (**ห้ามใช้รหัสผ่าน Gmail ปกติ**)

---

## 6. การรันระบบ

> ℹ️ **สำคัญ:** ต้องเปิด Terminal 2 หน้าต่างพร้อมกัน และต้องรัน **Backend ก่อน Frontend เสมอ**

**Terminal ที่ 1 — รัน FastAPI Backend:**

```bash
uvicorn api:app --reload --port 8000
```

รอจนเห็นข้อความ `Application startup complete` ก่อนเปิด Frontend

**Terminal ที่ 2 — รัน Streamlit Frontend:**

```bash
streamlit run frontend.py
```

จากนั้นเปิดเบราว์เซอร์ไปที่ **http://localhost:8501** เพื่อเริ่มใช้งาน (Backend API จะรันอยู่ที่ `http://localhost:8000`)

---

## 7. คู่มือการใช้งานเบื้องต้น

เมื่อเปิดเว็บแอป **TrueCheck AI — Fake News Detector** แล้ว สามารถใช้งานหลัก ๆ ได้ดังนี้:

1. **สมัครสมาชิก / เข้าสู่ระบบ** — ลงทะเบียนบัญชีผู้ใช้ใหม่ผ่านปุ่ม Register หรือเข้าสู่ระบบด้วยบัญชีเดิม (มีระบบยืนยันตัวตนผ่าน OTP ทางอีเมล)
2. **ตรวจสอบข่าว** — วางข้อความข่าว หรือใส่ URL ข่าว (ระบบจะดึงเนื้อหาผ่าน Apify ให้อัตโนมัติ) แล้วกดวิเคราะห์ ระบบจะแสดงผลว่าข่าวมีแนวโน้ม **จริง** หรือ **ปลอม** พร้อมค่าความมั่นใจ (confidence) และหมวดหมู่ข่าว
3. **ดูประวัติการตรวจสอบ** — ดูรายการข่าวที่เคยตรวจสอบไปแล้ว
4. **ให้ Feedback** — แจ้งความคิดเห็นหรือรายงานผลลัพธ์ที่ไม่ถูกต้อง เพื่อนำไปปรับปรุงระบบ
5. **แดชบอร์ด/สถิติ** — ดูภาพรวมข้อมูลข่าวที่ตรวจสอบผ่านระบบ
6. **หน้า Admin** (ถ้าเปิดใช้งาน `ENABLE_ADMIN`) — จัดการผู้ใช้และตรวจสอบข้อมูลระบบ

---

## 8. การพัฒนาโมเดลต่อ (Jupyter Notebooks)

หากต้องการพัฒนาโมเดลต่อหรือดูผลการทดลอง สามารถตั้งค่า Jupyter Notebook ผ่าน VS Code ได้ดังนี้:

```bash
# สร้าง virtual environment (ถ้ายังไม่ได้สร้าง)
python -m venv .venv

# ติดตั้ง Jupyter
pip install jupyter
```

จากนั้นเปิดไฟล์ `.ipynb` ใน VS Code, ตอนกด Run cell ครั้งแรกให้คลิก **Install ipykernel** ตามที่แจ้งเตือน และตรวจสอบว่า Kernel ที่มุมขวาบนถูกเลือกเป็น `.venv (Python 3.x.x)` ก่อนรันเสมอ

ไฟล์ Notebook หลักในโปรเจค:

| ไฟล์ | วัตถุประสงค์ |
|---|---|
| `main_progress.ipynb` | ติดตามความคืบหน้าและผลลัพธ์การเทรนโมเดล |
| `compare.ipynb` | เปรียบเทียบประสิทธิภาพของโมเดลแต่ละแบบ |
| `evaluate_inductive.py` | สคริปต์ประเมินผลโมเดลแบบ inductive |

---

## 9. การทดสอบระบบ

โปรเจคมีเอกสารและเคสทดสอบอยู่ในโฟลเดอร์ `test/`:

- `test/test_cases.txt` — รวมตัวอย่างเคสทดสอบ
- `test/UNIT_TESTS_DOCUMENTATION.md` — เอกสารอธิบายชุด unit test สำหรับฟังก์ชัน `predict_news()` โดยเฉพาะพารามิเตอร์ `query_timestamp` และ `alpha` (temporal decay)
- `test_db.py` — ทดสอบการเชื่อมต่อฐานข้อมูล

---

## 10. การแก้ปัญหาเบื้องต้น (Troubleshooting)

หากติดตั้งหรือรันระบบแล้วพบปัญหา ให้ลองตามขั้นตอนนี้:

1. ตรวจสอบว่าอยู่ในโฟลเดอร์โปรเจคที่ถูกต้อง และ virtual environment ถูก activate แล้ว
2. ตรวจสอบว่าไฟล์ `.env` มีอยู่จริงและกรอกค่าครบถ้วน (เทียบกับ `example env.txt`)
3. ตรวจสอบการเชื่อมต่ออินเทอร์เน็ตไปยัง Supabase
4. รันสคริปต์วินิจฉัยฐานข้อมูลเพื่อดูรายละเอียดปัญหา:

```bash
python diagnose_db.py
```

5. หากติดตั้งไลบรารีไม่สำเร็จ ลองบังคับติดตั้งใหม่:

```bash
pip install -r requirements.txt --force-reinstall
```

6. หากไฟล์โมเดล (`best_model.pth`) หรือ artifacts (`artifacts.pkl`) หายไปหรือไม่พบ ระบบจะแจ้งเตือนใน log — ตรวจสอบว่าไฟล์ทั้งสองอยู่ที่ root ของโปรเจค
