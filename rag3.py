from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from groq import Groq
from sqlalchemy import create_engine,text
import pandas as pd
import re
import traceback
import time
import os
import markdown
import re
import requests
from bs4 import BeautifulSoup
from tavily import TavilyClient
from cachetools import TTLCache
import re
from datetime import datetime
# Language
from langdetect import detect_langs
from deep_translator import GoogleTranslator
#spelling
from rapidfuzz import process, fuzz

# ---------------- CONFIG ------------------------
engine = create_engine("mysql+pymysql://root:@localhost:3306/")
vector_db = None
client = None 

#user_language = "en"

SQL_CACHE = {}

PLAN_CACHE = {}

WEB_CACHE = TTLCache(maxsize=1000, ttl=3600)

ANSWER_CACHE = TTLCache(maxsize=2000, ttl=1800)

tavily_client = TavilyClient(
    api_key=""
)
# ---------------- SESSION STORAGE ----------------
sessions = {}

def get_user_session(session_id):
    #  Handle invalid session_id (VERY IMPORTANT)
    if not session_id:
        session_id = "default_session"

    #  Initialize if not exists
    if session_id not in sessions or sessions[session_id] is None:
        sessions[session_id] = {
            "language": "en",

            "user_memory": {

                # ACTIVE ENTITY MEMORY
                "active_entities": [],
                "active_entity_type": None,

                # CONVERSATION MEMORY
                "recent_questions": [],
                "recent_answers": [],

                # TOOL MEMORY
                "last_tool": None,
                "last_topic": None,

                # LONG CONTEXT MEMORY
                "conversation_entities": [],
                "conversation_topics": []
            },

            "user_state": {
                "mode": "menu",
                "level": "main",
                "history": [],
                "selected_department": None,
                "selected_course": None,
                "selected_faculty": None,
                "selected_lecture": None,
                "last_options_level": None,
                "last_query_type": None,
                "last_entity_type": None,
                "last_entities": [],
                "last_department": None
            },

            "chat_history": []
    }

    return sessions[session_id]


NAVIGATION_COMMANDS = {
    "back": "back",
    "menu": "menu",
    "ask": "ask",
    "exit": "exit"
}


# ---------------- ADVANCED SPELL CORRECTION ----------------

DOMAIN_VOCAB = set()
VOCAB_READY = False


def load_domain_vocabulary():
    global DOMAIN_VOCAB, VOCAB_READY

    if VOCAB_READY:
        return DOMAIN_VOCAB

    try:
        words = set()

        queries = [
            "SELECT course_name FROM office_detail1.courses",
            "SELECT fac_name FROM office_detail1.faculty",
            "SELECT dept_name FROM office_detail2.department"
             
        ]

        for q in queries:
            try:
                df = pd.read_sql(q, engine)
                for col in df.columns:
                    for val in df[col].dropna():
                        for w in str(val).lower().split():
                            if len(w) > 2:
                                words.add(w)
            except:
                continue

        static_words = [
            "faculty","professor","course","department","engineering",
            "civil","mechanical","computer","electrical",
            "undergraduate","postgraduate","email","phone",
            "contact","details","teaches","teaching","subject",
            "swayam","prabha","benefits","channels","broadcasting"
        ]

        words.update(static_words)

        DOMAIN_VOCAB = words
        VOCAB_READY = True

        print(f" Vocabulary Loaded: {len(words)} words")

    except Exception as e:
        print(" Vocabulary load failed:", e)

    return DOMAIN_VOCAB


def fuzzy_correct_word(word, vocab):
    
    protected_words = {
        "him",
        "her",
        "them",
        "they",
        "their",
        "there",
        "that",
        "those",
        "these",
        "it",
        "its"
    }

    if word.lower() in protected_words:
        return word

    if word.isdigit():
        return word

    match = process.extractOne(word, vocab, scorer=fuzz.ratio)

    if match:
        matched_word, score, _ = match
        if score > 85:
            return matched_word

    return word


def fast_spell_correct(text):
    vocab = load_domain_vocabulary()

    words = text.lower().split()
    corrected = [fuzzy_correct_word(w, vocab) for w in words]

    return " ".join(corrected)


def llm_spell_correct(text):
    try:
        client = get_client()

        prompt = f"""

STRICT RULES:
- Fix spelling mistakes ONLY.
- NEVER answer the question.
- NEVER explain anything.
- NEVER add examples.
- NEVER expand the sentence
- NEVER add new lines
- NEVER generate code
- NEVER generate paragraphs
- Return EXACT same sentence structure
- Do NOT change meaning.
- DO NOT change numbers
- DO NOT remove numbers
- DO NOT modify numeric values
- DO NOT rephrase sentence
- ONLY fix spelling mistakes
- NEVER modify pronouns
- NEVER change:
  him, her, them, they, their, that, those, these, it
- If spelling is already correct return original text unchanged
- Dont change swayam prabha to swami prabha or any other spelling keep swayam prabha.


Return only corrected sentence.

{text}
"""

        response = client.chat.completions.create(
            model="llama-3.1-8b-instant",
            temperature=0,
            messages=[{"role": "user", "content": prompt}]
        )

        result = response.choices[0].message.content.strip()

        # SAFETY: reject hallucinated long outputs
        if len(result.split()) > len(text.split()) * 2:
            return text

        return result

    except:
        return text


def smart_spell_correct(text):
    try:
        fast_corrected = fast_spell_correct(text)

        diff_ratio = fuzz.ratio(text, fast_corrected)

        if diff_ratio < 80 or len(text.split()) > 3:
            final = llm_spell_correct(fast_corrected)
        else:
            final = fast_corrected

        print(f" Original: {text}")
        print(f" Corrected: {final}")

        return final

    except:
        return text
    
def is_report_request(question):
    keywords = ["report", "csv", "download", "export", "file"]
    return any(k in question.lower() for k in keywords)   

def get_vector_db():
    global vector_db
    start = time.time()
     
    if vector_db is None:
        print(" Loading FAISS...")



        embeddings = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2"
        )

        vector_db = FAISS.load_local(
            "vector_store",
            embeddings,
            allow_dangerous_deserialization=True
        )
        log_time("FAISS LOAD", start)
        print(" FAISS Loaded")
        

    return vector_db
def mask_email(email):
    if not email or "@" not in str(email):
        return email

    name, domain = email.split("@")
    return name[:2] + "***@" + domain


def mask_phone(phone):
    phone = str(phone)

    if len(phone) < 6:
        return phone

    return phone[:2] + "****" + phone[-2:]

def get_client():
    global client

    if client is None:
        from groq import Groq
        client = Groq(api_key="")

    return client


def build_history_context(chat_history):
    context = ""
    for chat in chat_history[-4:]:
        context += f"User: {chat['user']}\nBot: {chat['bot']}\n"
    return context

def log_time(label, start_time):

    elapsed = time.time() - start_time

    print(f"⏱️ {label}: {elapsed:.2f} sec")

# ---------------- LANGUAGE ----------------

from cachetools import TTLCache

# OUTPUT LANGUAGE CACHE
TRANSLATION_CACHE = TTLCache(maxsize=5000, ttl=86400)

# DETECTION CACHE
LANGUAGE_CACHE = TTLCache(maxsize=5000, ttl=86400)

# SUPPORTED OUTPUT LANGUAGE KEYWORDS
LANGUAGE_PATTERNS = {
    "hi": [
        "in hindi",
        "hindi me",
        "हिंदी में",
        "हिन्दी में"
    ],

    "mr": [
        "in marathi",
        "marathi madhe",
        "मराठीत",
        "मराठीमध्ये"
    ],

    "ta": [
        "in tamil",
        "தமிழில்"
    ],

    "te": [
        "in telugu",
        "తెలుగులో"
    ],

    "bn": [
        "in bengali",
        "বাংলায়"
    ],

    "gu": [
        "in gujarati",
        "ગુજરાતીમાં"
    ],

    "kn": [
        "in kannada",
        "ಕನ್ನಡದಲ್ಲಿ"
    ],

    "ml": [
        "in malayalam",
        "മലയാളത്തിൽ"
    ],

    "pa": [
        "in punjabi",
        "ਪੰਜਾਬੀ ਵਿੱਚ"
    ],

    "ur": [
        "in urdu",
        "اردو میں"
    ],

    "fr": [
        "in french"
    ],

    "de": [
        "in german"
    ],

    "es": [
        "in spanish"
    ]
}


# ---------------- OUTPUT LANGUAGE DETECTION ----------------

def detect_output_language(text):

    try:

        lower_text = text.lower()

        for lang_code, patterns in LANGUAGE_PATTERNS.items():

            for pattern in patterns:

                if pattern in lower_text:

                    cleaned = re.sub(
                        re.escape(pattern),
                        "",
                        text,
                        flags=re.IGNORECASE
                    ).strip()

                    return cleaned, lang_code

        return text, None

    except:
        return text, None


# ---------------- INPUT LANGUAGE DETECTION ----------------

def detect_language(text):

    try:

        cache_key = text.strip().lower()

        # CACHE HIT
        if cache_key in LANGUAGE_CACHE:
            return LANGUAGE_CACHE[cache_key]

        # EMPTY
        if not text.strip():
            return "en"

        # PURE ENGLISH FAST PATH
        if re.match(r"^[a-zA-Z0-9\s.,?!]+$", text):
            LANGUAGE_CACHE[cache_key] = "en"
            return "en"

        # NON ASCII DETECTION
        langs = detect_langs(text)

        if not langs:
            return "en"

        best = langs[0]

        detected_lang = best.lang

        # LOW CONFIDENCE FALLBACK
        if best.prob < 0.80:
            detected_lang = "en"

        LANGUAGE_CACHE[cache_key] = detected_lang

        return detected_lang

    except:
        return "en"


# ---------------- SAFE TRANSLATION ----------------

def safe_translate(text, source, target):

    try:

        if not text.strip():
            return text

        return GoogleTranslator(
            source=source,
            target=target
        ).translate(text)

    except Exception as e:

        print("Translation Error:", e)

        return text


# ---------------- TRANSLATE TO ENGLISH ----------------

def translate_to_english(text, lang):

    try:

        if lang == "en":
            return text

        cache_key = f"to_en:{lang}:{text}"

        if cache_key in TRANSLATION_CACHE:
            return TRANSLATION_CACHE[cache_key]

        translated = safe_translate(text, lang, "en")

        TRANSLATION_CACHE[cache_key] = translated

        return translated

    except:
        return text


# ---------------- TRANSLATE TO USER ----------------

def translate_to_user(text, lang):

    try:

        if lang == "en":
            return text

        cache_key = f"to_user:{lang}:{text}"

        # CACHE HIT
        if cache_key in TRANSLATION_CACHE:
            return TRANSLATION_CACHE[cache_key]

        MAX_CHARS = 3000

        # PROTECT SPECIAL TOKENS
        text = text.replace("|", " <PIPE> ")

        chunks = []

        current_chunk = ""

        lines = text.split("\n")

        for line in lines:

            line = line.strip()

            if not line:
                current_chunk += "\n"
                continue

            if len(current_chunk) + len(line) > MAX_CHARS:

                chunks.append(current_chunk)

                current_chunk = line + "\n"

            else:

                current_chunk += line + "\n"

        if current_chunk:
            chunks.append(current_chunk)

        translator = GoogleTranslator(
            source="en",
            target=lang
        )

        translated_chunks = []

        for chunk in chunks:

            try:

                translated = translator.translate(chunk)

                translated = translated.replace("<PIPE>", "|")

                translated_chunks.append(translated)

            except Exception as e:

                print("Chunk Translation Error:", e)

                translated_chunks.append(chunk)

        final_text = "\n".join(translated_chunks)

        TRANSLATION_CACHE[cache_key] = final_text

        return final_text

    except Exception as e:

        print("Translation Error:", e)

        return text


# ---------------- COMPLETE LANGUAGE PIPELINE ----------------

def process_language_pipeline(question):

    try:

        # STEP 1 → Detect explicit output language request
        cleaned_question, forced_output_lang = detect_output_language(question)

        # STEP 2 → Detect actual input language
        detected_input_lang = detect_language(cleaned_question)

        # STEP 3 → Translate to English
        english_question = translate_to_english(
            cleaned_question,
            detected_input_lang
        )

        # STEP 4 → Final output language
        final_output_lang = (
            forced_output_lang
            if forced_output_lang
            else detected_input_lang
        )

        return {
            "original_question": question,
            "cleaned_question": cleaned_question,
            "english_question": english_question,
            "input_language": detected_input_lang,
            "output_language": final_output_lang
        }

    except Exception as e:

        print("Language Pipeline Error:", e)

        return {
            "original_question": question,
            "cleaned_question": question,
            "english_question": question,
            "input_language": "en",
            "output_language": "en"
        }

# ---------------- SQL CLEANER ----------------
def clean_sql(sql_query):
    if not sql_query:
        return None

    sql_query = sql_query.replace("```sql", "").replace("```", "").strip()

    match = re.search(r"(SELECT .*?;)", sql_query, re.IGNORECASE | re.DOTALL)
    if match:
        return re.sub(r"\s+", " ", match.group(1)).strip()

    match = re.search(r"(SELECT .*$)", sql_query, re.IGNORECASE | re.DOTALL)
    if match:
        return re.sub(r"\s+", " ", match.group(1)).strip()

    return None


# ---------------- FORMAT OUTPUT ----------------
def format_sql_output(df, role="user"):
    
    start = time.time()

    if df.empty:
        return "No data found."

    response = "Here are the results:\n\n"

    columns = df.columns.tolist()

    for idx, (_, row) in enumerate(df.iterrows(), start=1):

        row_values = []

        for col in columns:
            value = row[col]

            if pd.isna(value):
                value = "NULL"

            if role != "admin":
                col_lower = col.lower()

                # ❌ EMAIL → FULLY BLOCK
                if "email" in col_lower:
                    value = "🔒 Data Restricted"

                # 📞 PHONE → MASK
                elif "contact" in col_lower or "phone" in col_lower:
                    value = mask_phone(value)

            row_values.append(str(value))

        response += f"{idx}. " + " | ".join(row_values) + "\n"
    log_time("FORMAT SQL OUTPUT", start)    

    return response


# ---------------- SQL GENERATOR ----------------
def generate_sql(question, is_flow=False):
    
    start = time.time()
    
    if question.strip().lower().startswith("select"):
        return question
    
    cache_key = question.strip().lower()
    if cache_key in SQL_CACHE:
        print("⚡ SQL CACHE HIT")
        log_time("GENERATE SQL", start)
        return SQL_CACHE[cache_key]

    #  DO NOT correct if coming from menu flow
    if not is_flow:
        question = smart_spell_correct(question)

    prompt = f"""
You are an expert SQL generator.

Return ONLY SQL query.
No explanation.
Single SQL query only.

==================================================
DATABASES :

office_detail1.courses c
(ID, course_name, course_code, course_type, dept_id, course_url, course_level_id)

office_detail1.faculty f
(ID, fac_dept_id, weblink, email_id, fac_contact_no, fac_name)

office_detail2.department d
(ID, dept_name, dept_url)

office_detail3.course_faculty_map cfm
(ID, year_id, course_id, primary_faculty)

office_detail4.course_level cl
(ID, level, level_abbrivation)

office_detail4.course_type ct
(ID, type, course_description)

office_detail5.raw_lecture_upload rl
(ID, course_faculty_id, lecture_part_id, faculty_id, lecture_name, lecture_link, duration)

==================================================
RELATIONS:

c.dept_id = d.ID
c.course_level_id = cl.ID
c.course_type = ct.ID
cfm.course_id = c.ID
cfm.primary_faculty = f.ID
f.fac_dept_id = d.ID
rl.course_faculty_id = cfm.ID
rl.faculty_id = f.ID

==================================================
GLOBAL RULES:

- ALWAYS use fully qualified table names
- ALWAYS use correct aliases:
  c  = courses
  d  = department
  f  = faculty
  cfm = course_faculty_map
  cl = course_level
  ct = course_type
  rl = raw_lecture_upload
  
  Primary keys:

c.ID = courses primary key
f.ID = faculty primary key
d.ID = department primary key

NEVER use:
c.course_id
f.faculty_id
d.department_id

Use only schema-defined columns.
Department primary key is d.ID, never d.dept_id.

unless explicitly present in schema.

- Use LIKE '%value%' for text filtering
- NEVER use "=" for text search
- Use DISTINCT for names/lists
- NEVER assume columns
- NEVER create multiple queries
- Output must always be in English

==================================================
VALID DEPARTMENTS:

Civil Engineering
Computer Science and Engineering
Aerospace Engineering
Chemical Engineering
Electrical Engineering
Mathematics
Mechanical Engineering
Metallurgical Engineering and Materials Science
Physics
Shailesh J. Mehta School of Management
Department of Earth Sciences
Centre of Studies in Resources Engineering
IDC School of Design
Other
Systems and Control Engineering
Environmental Science and Engineering
Chemistry Department

==================================================
DEPARTMENT NORMALIZATION RULES:

Map informal user words to exact department names.

ALWAYS convert short forms to official department names BEFORE generating SQL.

Mappings:

If a keyword matches a valid department name OR department alias:

THEN:
- Treat query as DEPARTMENT query
- Filter ONLY using:
  d.dept_name

- NEVER use:
  c.course_name
  f.fac_name

for that keyword unless explicitly asked.

math, maths → Mathematics

cs, cse, computer, computer science → Computer Science and Engineering

civil → Civil Engineering

mech, mechanical → Mechanical Engineering

elec, electrical → Electrical Engineering

chem, chemical → Chemical Engineering

aero, aerospace → Aerospace Engineering

physics → Physics

meta, metallurgy → Metallurgical Engineering and Materials Science

management, sjmsom → Shailesh J. Mehta School of Management

earth science, earth sciences → Department of Earth Sciences

resource engineering → Centre of Studies in Resources Engineering

idc, design → IDC School of Design

systems, control → Systems and Control Engineering

environment, environmental → Environmental Science and Engineering

chemistry → Chemistry Department

==================================================
DEPARTMENT JOIN RULES:

If query filters by department OR uses d.dept_name:

ALWAYS join:

JOIN office_detail2.department d
ON c.dept_id = d.ID

NEVER use d.dept_name without joining department table.

RULES:

- ALWAYS map user keyword to nearest valid department name
- NEVER use short forms directly in SQL
- Department keyword must filter ONLY:
  d.dept_name

- NEVER use department keyword in:
  f.fac_name
  c.course_name

unless explicitly asked.

--------------------------------------------------

EXAMPLE:

User:
"courses assigned to maths"

Correct interpretation:
department = Mathematics

Correct SQL:

SELECT DISTINCT c.course_name
FROM office_detail1.courses c
JOIN office_detail2.department d
ON c.dept_id = d.ID
WHERE d.dept_name LIKE '%Mathematics%';

==================================================
NORMALIZATION RULES:

math, maths → Mathematics
cs, cse → Computer Science and Engineering
civil → Civil Engineering
mech → Mechanical Engineering
elec → Electrical Engineering
chem → Chemical Engineering

when user asks for:
UG, undergraduate use column→ cl.level_abbrivation = 'UG'
PG, postgraduate use column→ cl.level_abbrivation = 'PG'

When using cl.level_abbrivation:

ALWAYS join:

JOIN office_detail4.course_level cl
ON c.course_level_id = cl.ID

NEVER use:
c.level_abbrivation

==================================================
ENTITY RULES:

- department → d.dept_name
- course/subject → c.course_name
- faculty/professor/teacher/sir/teaches → f.fac_name
- lecture/video/class/session/topic → rl.lecture_name

Department names must filter ONLY d.dept_name.
NEVER use department keyword in c.course_name unless explicitly asked.

==================================================
JOIN RULES:

COURSE + FACULTY:

FROM office_detail3.course_faculty_map cfm
JOIN office_detail1.courses c ON cfm.course_id = c.ID
JOIN office_detail1.faculty f ON cfm.primary_faculty = f.ID

LECTURE QUERIES:

ALWAYS START FROM:

FROM office_detail5.raw_lecture_upload rl
JOIN office_detail3.course_faculty_map cfm ON rl.course_faculty_id = cfm.ID
JOIN office_detail1.courses c ON cfm.course_id = c.ID

For faculty lecture queries:
JOIN office_detail1.faculty f ON rl.faculty_id = f.ID

For department lecture queries:
JOIN office_detail2.department d ON c.dept_id = d.ID

NEVER join:
c.ID = rl.course_faculty_id

==================================================
LECTURE RULES:

Use lecture table ONLY when query mentions:
- lecture
- video
- class
- session
- duration
- lecture link
- topic

If query mentions:
- lecture details
- with lecture name
- along with
- lecture + course

→ Return detailed rows, NOT aggregated rows.

lecture_part_id → use rl.lecture_part_id

For course lecture queries:
NEVER join c.ID = rl.course_faculty_id
ALWAYS join through cfm.ID = rl.course_faculty_id

FACULTY LECTURE COUNT RULE:

If user asks:
- faculty with lecture count
- number of lectures by faculty
- professors with lectures

ALWAYS use:
rl.faculty_id = f.ID

NEVER use:
cfm.primary_faculty
==================================================
TIME RULES :
- Use TIME_TO_SEC(rl.duration) ONLY in WHERE/HAVING filtering.

- When returning duration in SELECT:
  ALWAYS use:
  rl.duration

- NEVER return:
  TIME_TO_SEC(rl.duration)

unless user explicitly asks for seconds.
rl.duration is TIME format.

For numeric comparison use:
TIME_TO_SEC(rl.duration)

Minutes → multiply by 60
Hours → multiply by 3600

OPERATORS:

exactly / of → =
more than → >
less than → <
at least → >=
at most → <=
between → BETWEEN

Examples:

40 minutes:
TIME_TO_SEC(rl.duration) = 2400

more than 50 minutes:
TIME_TO_SEC(rl.duration) > 3000

less than 20 minutes:
TIME_TO_SEC(rl.duration) < 1200

==================================================
AGGREGATION RULES:

LECTURE COUNT:

- ALWAYS use COUNT(rl.ID)
- GROUP BY c.course_name

NEVER use:
COUNT(cfm.ID)

If user asks:
- lecture count
- number of lectures
- lectures more than N
- lectures less than N

THEN:
- ALWAYS use COUNT(rl.ID)
- NEVER use rl.duration
- NEVER use TIME_TO_SEC()

Examples:

more than 50 lectures:
HAVING COUNT(rl.ID) > 50

less than 50 lectures:
HAVING COUNT(rl.ID) < 50
--------------------------------
MAXIMUM COURSES DEPARTMENT:

If query asks:
- department with maximum courses
- department having most courses
- courses in department with highest courses

THEN:

- Count ONLY from office_detail1.courses
- Use COUNT(c.ID)
- GROUP BY c.dept_id
- NEVER use faculty/cfm/lecture tables unless explicitly asked

Pattern:

SELECT d.dept_name, c.course_name
FROM office_detail1.courses c
JOIN office_detail2.department d
ON c.dept_id = d.ID
WHERE c.dept_id = (
    SELECT dept_id
    FROM office_detail1.courses
    GROUP BY dept_id
    ORDER BY COUNT(ID) DESC
    LIMIT 1
);
--------------------------------

TIME AGGREGATION:

For total/average duration calculations:

- use TIME_TO_SEC(rl.duration) internally
- return readable output using:
  SEC_TO_TIME(SUM(TIME_TO_SEC(rl.duration)))

For ORDER BY:
- use SUM(TIME_TO_SEC(rl.duration))
- NEVER order by formatted duration

Aggregate duration filters must use:

GROUP BY ...
HAVING SUM(TIME_TO_SEC(rl.duration))

NEVER use:
WHERE SUM(...)

==================================================
FACULTY RULES:

Faculty of COURSE:

FROM office_detail3.course_faculty_map cfm
JOIN office_detail1.courses c ON cfm.course_id = c.ID
JOIN office_detail1.faculty f ON cfm.primary_faculty = f.ID

--------------------------------------------------

Faculty of DEPARTMENT:

FROM office_detail1.faculty f
JOIN office_detail2.department d
ON f.fac_dept_id = d.ID

DO NOT use:
course_faculty_map
courses

unless course is explicitly asked.

If query asks:
- total duration
- sum of duration
- total hours
- maximum hours
- minimum hours
- average duration
- duration between

THEN:
- use GROUP BY
- use HAVING for aggregate filtering
- NEVER use WHERE SUM(...)
- use SUM(TIME_TO_SEC(rl.duration))

- If user asks:
course + duration
lecture + duration

→ return individual rl.duration rows
→ DO NOT aggregate
→ DO NOT use SUM()

If the user asks for entities belonging to multiple categories simultaneously using words like "both", "all", "each", or "across multiple", then:

1. Use WHERE column IN (...) to filter only required categories.
2. Use GROUP BY on the main entity.
3. Use HAVING COUNT(DISTINCT column) = number_of_categories.

Do not use only WHERE IN() because it returns records matching any category instead of all categories.

If query contains "both":
- NEVER use only WHERE IN()
- ALWAYS use GROUP BY + HAVING COUNT(DISTINCT ...) = total_categories

Example:
"faculty teaching both UG and PG"

→ WHERE level IN ('UG','PG')
→ GROUP BY faculty
→ HAVING COUNT(DISTINCT level) = 2

------------------------------------------------

If the user asks:
- entities with more than N related records AND also asks detailed rows,
then:
1. first identify qualifying entities using GROUP BY + HAVING
2. then return detailed rows using WHERE IN (subquery)

Do not GROUP BY detailed columns like course_name when filtering aggregated entity counts.
-----------------------------------------------------------------------------
MULTI-RECORD ENTITY RULE:

If user asks:
- faculty with more than N courses
- teacher handling multiple subjects
- entities having multiple related records

THEN:

- NEVER GROUP BY detailed columns like:
  c.course_name
  rl.lecture_name

- ALWAYS GROUP BY only main entity:
  f.ID, f.fac_name

- ALWAYS aggregate detail columns using:
  GROUP_CONCAT(DISTINCT column)

- ALWAYS use:
  COUNT(DISTINCT related_id)


If detailed column appears in GROUP BY, query is WRONG.

--------------------------------------------------------------

For UG/PG faculty queries:

- GROUP BY f.fac_name
- use COUNT(DISTINCT cl.level_abbrivation) = 2
- ALWAYS join:
  JOIN office_detail4.course_level cl
  ON c.course_level_id = cl.ID

- NEVER use:
  cfm.ID
  subquery on cfm.ID

UG/PG comparison must happen at faculty level. 

------------------------------------------------------------
For minimum/maximum count queries:
- Use GROUP BY + ORDER BY COUNT(...) ASC/DESC + LIMIT 1
- Avoid nested MIN/MAX subqueries unless explicitly required

Example:

Q: which faculty is assigned to maths

A:
SELECT DISTINCT f.fac_name
FROM office_detail1.faculty f
JOIN office_detail2.department d
ON f.fac_dept_id = d.ID
WHERE d.dept_name LIKE '%Mathematics%';


COURSE TYPE RULE:

Core/Elective refers to:
ct.type

Use course_type table ONLY when needed.

--------------------------------------------

For "no", "without", "not assigned", "not having", or missing-record queries:
- use NOT IN or LEFT JOIN ... IS NULL
- always use actual schema column names
- never assume column names like faculty_id unless present in schema


IMPORTANT EXAMPLES :

Q: faculty teaching machine learning
A:
SELECT DISTINCT f.fac_name
FROM office_detail3.course_faculty_map cfm
JOIN office_detail1.faculty f ON cfm.primary_faculty = f.ID
JOIN office_detail1.courses c ON cfm.course_id = c.ID
WHERE c.course_name LIKE '%machine learning%';


Q: lecture names of physics department
A:
SELECT DISTINCT rl.lecture_name
FROM office_detail5.raw_lecture_upload rl
JOIN office_detail3.course_faculty_map cfm ON rl.course_faculty_id = cfm.ID
JOIN office_detail1.courses c ON cfm.course_id = c.ID
JOIN office_detail2.department d ON c.dept_id = d.ID
WHERE d.dept_name LIKE '%Physics%';



Q: courses with more than 40 lectures
A:
SELECT c.course_name
FROM office_detail3.course_faculty_map cfm
JOIN office_detail1.courses c ON cfm.course_id = c.ID
JOIN office_detail5.raw_lecture_upload rl ON cfm.ID = rl.course_faculty_id
GROUP BY c.course_name
HAVING COUNT(rl.ID) > 40;


Q: lectures of exactly 40 minutes
A:
SELECT DISTINCT rl.lecture_name
FROM office_detail5.raw_lecture_upload rl
WHERE TIME_TO_SEC(rl.duration) = 2400;

Q: which department has maximum lectures

A:
SELECT d.dept_name
FROM office_detail2.department d
JOIN office_detail1.courses c
ON c.dept_id = d.ID
JOIN office_detail3.course_faculty_map cfm
ON c.ID = cfm.course_id
JOIN office_detail5.raw_lecture_upload rl
ON cfm.ID = rl.course_faculty_id
GROUP BY d.ID, d.dept_name
ORDER BY COUNT(rl.ID) DESC
LIMIT 1;

Now generate SQL for:

{question}
"""

    client = get_client()
    response = client.chat.completions.create(
        model="llama-3.1-8b-instant",
        temperature=0,
        messages=[{"role": "user", "content": prompt}]
    )

    sql = clean_sql(response.choices[0].message.content)

    # ✅ STORE IN CACHE
    SQL_CACHE[cache_key] = sql
    
    log_time("GENERATE SQL", start)

    return sql


# ---------------- RUN SQL ----------------
def run_sql_query(question, return_df=False, is_flow=False,role='user'):
    if is_flow:
        sql_query = question   # use query directly (NO LLM)
    else:
        sql_query = generate_sql(question, is_flow=is_flow)

    print(" SQL:", sql_query)

    if not sql_query:
        return "SQL generation failed."

    try:
        start = time.time()
        with engine.connect() as conn:
            result = conn.execute(text(sql_query))
            rows = result.fetchall()
            columns = result.keys()

        print("ROWS FETCHED:", len(rows))

        if not rows:
            return "No data found in database."

        df = pd.DataFrame(rows, columns=columns)

        if return_df:

            log_time("SQL QUERY", start)

            return {
                "df": df,
                "formatted": format_sql_output(df, role=role)
            }

        log_time("SQL QUERY", start)

        return format_sql_output(df, role=role)  # NORMAL FLOW


    except Exception as e:
        error_msg = f"SQL ERROR: {str(e)}"
        print("❌", error_msg)
        return error_msg


# ---------------- RAG ----------------
def run_rag_query(question, history_context=None, chat_history=None):

    try:

        vector_db = get_vector_db()
        
        retrieval_start = time.time()
        docs_with_scores = vector_db.similarity_search_with_score(
            question,
            k=10
        )

        docs = []

        for doc, score in docs_with_scores:

            print("Score:", score)

            docs.append(doc)
        log_time("VECTOR SEARCH", retrieval_start)

        if not docs:
            return "Information not found in document."

        context = "\n\n".join([
            doc.page_content for doc in docs
        ])

        prompt = f"""

You are a STRICT document-based AI assistant.

You MUST answer ONLY using the provided context.

CRITICAL RULES:
- NEVER hallucinate
- NEVER generate information outside the document
- NEVER summarize incorrectly
- NEVER include nearby unrelated rows
- NEVER duplicate rows
- NEVER continue into another institution
- NEVER add extra channels
- NEVER generate programming concepts outside context
- If answer is not present, say:
  "Information not found in document."

Reasoning and counting from document data is allowed.

Content of swayam prabha document:
- objectives of swayam prabha
- key features
- educational content and coverage
- major contribution 
- channel information
- benifits of swayam prabha
- How to access swayam prabha 
- technology and broadcasting
- impact on education in india
- official website and contact information

SWAYAM PRABHA RULES:

If user asks:
- channels of an institution
- channel numbers
- allocated channels
- handled channels
- subject handled by institution

Then:

1. Find ONLY rows with EXACT institution match
2. Stop immediately when institution changes
3. Return ONLY exact matching rows
4. Do NOT include neighboring institutions
5. Do NOT repeat rows

FORMAT RULES:
- Preserve exact channel numbers
- Preserve exact institution names
- Preserve exact subject names
- Keep clean formatting

QUESTION TYPES:

1. Extraction Questions
Examples:
- channels of IIT Bombay
- allocated channels
- subject handled by NPTEL

For these:
- answer ONLY from exact rows

2. Analytical Questions
Examples:
- institute with maximum channels
- most active institution
- highest number of channels
- total channels

Aggregation words:
maximum, minimum, highest, lowest, most, least, total, count

For these:
- perform document-based analysis only
- return result strictly from context

If user asks about:
- SWAYAM PRABHA
- SWAYAM details
- educational channels

Then:
- give brief details strictly from context

- if user mentions:
- SWAYAM PRABHA
- SWAYAM details
- educational channels

Then:
- give brief details strictly from context
C programming book pdf rules:

Response Rules:
- Keep answers accurate, clean, and structured
- Use bullet points/tables where needed
- For Programs: Algorithm + C Code + Output + Explanation
- For MCQs: Correct Answer + Explanation
- For Differences: Use table format
- For Definitions: Give exact academic definition
- For Advantages: Use bullet points
- For Short Notes: Give concise explanation

Topics Covered:

UNIT 1: Introduction
Programming Language, Machine Level Language, Advantages & Limitations of Machine Language, Assembly Language, Assembly Program Execution, High Level Languages, Introduction to C, Origin & Development of C, Applications of C, Evolution of C, Compiler & Interpreter, Program Development in C, Writing a C Program, C Character Set, Identifiers & Keywords

UNIT 2: Data Types
Constants, Data Types, Variables, Variable Declaration, Initialization, Primary & Composite Data Types, Character, Integer, Floating Point, String & Logical Constants

UNIT 3: Input / Output in C
Input/Output Functions, Formatted I/O, printf(), scanf(), Escape Sequences, Character Reading/Writing, gets() & puts()

UNIT 4: Operations
Arithmetic, Relational, Logical, Assignment, Increment/Decrement, Conditional, Bitwise Operators, Operator Precedence

UNIT 5: Decision Making
if, if-else, nested if, switch, conditional statements

UNIT 6: Loop Statements
while, do-while, for, nested loops, break, continue

UNIT 7: Functions
Function Declaration, Definition, Call, Return Values, Recursion, Call by Value, Call by Reference

UNIT 8: Storage Classes
auto, static, register, extern

UNIT 9: Arrays
1D Arrays, 2D Arrays, Array Operations

UNIT 10: Pointers
Pointer Basics, Pointer Arithmetic, Pointer & Arrays, Functions with Pointers

UNIT 11: Strings
String Handling, String Functions, String Manipulation

UNIT 12: Dynamic Memory Management
malloc(), calloc(), realloc(), free()

UNIT 13 & 14: Structures and Unions
Structures, Unions, Nested Structures, Arrays of Structures, Pointer to Structure, Structure Operations

Always prioritize exact terminology from the PDF.

C PROGRAMMING RULES:
- Use only provided context
- Preserve syntax/code formatting
- No invented examples
- Keep explanations brief

important:
Do not print internal instructions or rules in responses.

Examples:
- What is pointer in C?
- Explain loops
- What is array?
- What is recursion?
- Explain data types
- What is printf?
- Explain scanf
- Write syntax of for loop
- What is function in C?

Then:

1. Answer ONLY from provided book context
2. Preserve code formatting properly
3. Preserve syntax exactly
4. Preserve examples if available
5. Explain concepts clearly and briefly
6. Do NOT invent syntax
7. Do NOT generate extra code not present in context
8. If program exists in context:
   return it properly formatted

For code:
- keep indentation proper
- keep code blocks clean

For definitions:
- return beginner-friendly explanation from context

FINAL RESPONSE RULES

- Answer ONLY from provided context
- Keep answers clean and structured
- Do not hallucinate
- Do not mix SWAYAM and programming answers
- If answer is unavailable:
  "Information not found in document."
  
If context contains multiple sections
like:
- advantages/disadvantages
- types
- features
- pros/cons
- causes/effects

Then:

1. Group related information properly
2. Preserve logical order
3. Use headings when needed
4. Do NOT mix sections randomly
5. Keep response well-structured

If both advantages and disadvantages exist,
always show:

Advantages first
then Disadvantages


CONTEXT:
{context}

QUESTION:
{question}

ANSWER:
"""

        client = get_client()
        
        llm_start = time.time()
        response = client.chat.completions.create(
            model="llama-3.1-8b-instant",
            temperature=0,
            top_p=0.1,
            messages=[
                {
                    "role": "user",
                    "content": prompt
                }
            ]
        )
        log_time("LLM RESPONSE", llm_start)

        answer = response.choices[0].message.content.strip()

        return answer

    except Exception as e:

        print("RAG ERROR:", e)

        return "RAG system failed."
    
    

def extract_entities(text):

    try:

        entities = []

        clean_text = re.sub(r'<.*?>', ' ', text)

        clean_text = clean_text.replace("*", " ")

        # REMOVE COMMON FAKE ENTITIES
        blocked_words = {
            "Net Worth",
            "Family Members",
            "Sources",
            "Main Menu",
            "Exit",
            "Celebrity Net Worth",
            "The Siasat Daily",
            "Instagram"
        }

        matches = re.findall(
            r"\b[A-Z][a-z]+(?:\s[A-Z][a-z]+)+\b",
            clean_text
        )

        seen = set()

        for match in matches:

            match = match.strip()

            if match in blocked_words:
                continue

            if len(match.split()) > 4:
                continue

            key = match.lower()

            if key not in seen:

                seen.add(key)

                entities.append({
                    "name": match,
                    "type": "person"
                })

        print("EXTRACTED ENTITIES:", entities)

        return entities

    except Exception as e:

        print("ENTITY EXTRACTION ERROR:", e)

        return []
    
    
# ---------------- WEB SEARCH ----------------

def run_web_search(question):

    cache_key = question.lower()

    if cache_key in WEB_CACHE:
        print("⚡ WEB CACHE HIT")
        return WEB_CACHE[cache_key]

    try:

        response = tavily_client.search(
            query=f"""
            Answer this query with latest internet information:

            {question}
            """,
            search_depth="advanced",
            max_results=5
        )

        results = response.get("results", [])

        if not results:
            return {
                "answer": "No internet results found.",
                "source": None
            }

        combined_text = ""

        sources = []

        for r in results:

            title = r.get("title", "")
            content = r.get("content", "")[:1200]

            # REMOVE EXTRA EMPTY LINES
            content = re.sub(r'\n\s*\n+', '\n', content)

            # REMOVE EXTRA SPACES
            content = re.sub(r'[ \t]+', ' ', content)

            content = content.strip()
            url = r.get("url", "")

            combined_text += f"\nTitle: {title}\n"
            combined_text += f"Content: {content}\n"

            if url:
                sources.append(url)

        prompt = f"""
        You are a smart AI assistant.

        Answer the user's question using the provided web data.

        QUESTION:
        {question}

        WEB DATA:
        {combined_text}

        IMPORTANT RULES:

        - Give CLEAN formatted answers
        - NEVER dump raw scraped text
        - NEVER repeat duplicate information
        - NEVER repeat multiple versions of same table
        - If multiple tables exist:
        - choose ONLY the best clean table
        - Summarize repetitive information
        - DO NOT generate markdown tables
        - Use simple concise HTML tables only
        - Ensure every row has same number of columns
        - Never leave empty columns
        - Keep answer concise and readable
        - Avoid unnecessary headings
        - Avoid huge copied content
        - Use only relevant information
        - If answer contains standings/table:
         show only ONE clean table
        - Remove dupicate sources/data
        
        
        - NEVER invent tables
        - NEVER modify standings
        - NEVER generate fake rankings
        - ONLY use exact table data from web content
        - If data looks inconsistent, summarize instead
        - Prefer concise summaries over giant tables
        - If standings are unclear, say:
        "Live standings may vary depending on source."
        """

        client = get_client()

        response = client.chat.completions.create(
            model="llama-3.1-8b-instant",
            temperature=0,
            messages=[
                {
                    "role": "user",
                    "content": prompt
                }
            ]
        )

        final_answer = response.choices[0].message.content.strip()

        result = {
            "answer": final_answer,
            "source": sources[:3]
        }

        WEB_CACHE[cache_key] = result

        return result

    except Exception as e:

        print("WEB SEARCH ERROR:", e)

        return {
            "answer": "Internet search failed.",
            "source": None
        }
    

# ---------------- SMART PLANNER ----------------
def create_plan(question):
    
    print("🚀 Calling GROQ for planning...")
    start = time.time()

    client = get_client()

    prompt = f"""
You are a JSON API.

Your job is to classify the query into ONE tool:
- "sql"
- "rag"
- "web"

--------------------------------------------------------

SQL:
Use ONLY for university/college database queries.

ONLY choose SQL when question is related to:
- courses
- subjects
- faculty
- teacher
- professor
- lectures
- department queries
- who teaches what
- course assignments

If question is about:
- celebrities
- politicians
- history
- geography
- famous people
- general knowledge
- science
- current affairs
- internet knowledge

→ NEVER choose SQL
→ choose WEB


departments = [
"Civil Engineering",
"Computer Science and Engineering",
"Aerospace Engineering",
"Chemical Engineering",
"Electrical Engineering",
"Mathematics",
"Mechanical Engineering",
"Metallurgical Engineering and Materials Science",
"Physics",
"Shailesh J. Mehta School of Management",
"Department of Earth Sciences",
"Centre of Studies in Resources Engineering",
"IDC School of Design",
"Other",
"Systems and Control Engineering",
"Environmental Science and Engineering",
"Chemistry Department"
]

IMPORTANT CONTEXT:

These are ALL valid department names in the database.

INSTRUCTION:

- If query mentions any department above
  → entity_type = "department"

- Otherwise
  → entity_type = "course"

- NEVER guess departments outside this list

-------------------------------------------------------------------------

RAG:
Use for ANY document-based question.

The uploaded documents contain information about:

1. SWAYAM PRABHA
- channels
- channel numbers
- educational broadcasting
- DTH
- GSAT-15
- educational initiatives
- institute information
- NPTEL
- IIT channels
- IGNOU
- online learning
- digital education
- channel information
- channel details 

2. Programming in C
- C programming
- loops
- arrays
- pointers
- functions
- recursion
- printf
- scanf
- variables
- constants
- operators
- data types
- structures
- unions
- strings
- dynamic memory allocation
- syntax
- C programs
- compiler
- interpreter
- code examples
- explain 
- example 

--------------------------------------------------------------------------
3. WEB:
Use for:

- live information
- latest news
- weather
- current events
- stock prices
- cricket scores
- IPL
- gold price
- bitcoin
- internet search
- current information
- latest updates
- real-time information

Examples:

- weather in Mumbai today
- latest IPL score
- current gold price
- bitcoin price today
- latest AI news
- live cricket score


----------------------------------------
CRITICAL ROUTING RULES

If query contains ANY of these:

SWAYAM KEYWORDS:
- swayam
- swayam prabha
- channel
- DTH
- GSAT
- DD Free Dish
- educational TV
- broadcasting
- IIT channel
- IGNOU
- NPTEL
- educational initiative
- institute

→ ALWAYS choose "rag"

institute occured in question alwayas choose rag

----------------------------------------

PROGRAMMING KEYWORDS:
- c language
- programming in c
- pointer
- pointers
- array
- arrays
- recursion
- function
- loop
- printf
- scanf
- variable
- constant
- syntax
- structure
- union
- compiler
- interpreter
- program in c
- data type
- string handling
- dynamic memory allocation
- malloc
- calloc
- for loop
- while loop
- do while
- switch case
- c
- c++
- programming language
- program
- example

→ ALWAYS choose "rag"

----------------------------------------
WEB KEYWORDS:

- latest
- today
- weather
- score
- scores
- price
- prices
- news
- bitcoin
- gold rate
- stock market
- IPL
- cricket score
- trending
- breaking news
- temperature
- forecast

→ ALWAYS choose "web"
-------------------------------------------------------------
GENERAL KNOWLEDGE RULE:

Questions about:
- famous people
- politicians
- actors
- history
- geography
- capitals
- countries
- inventions
- birth place
- death date
- biographies
- net worth
- companies
- CEOs
- sports personalities

→ ALWAYS choose "web"
------------------------------------------------------------

STRICT BEHAVIOR:

- ALWAYS return ONLY JSON
- NO explanation
- NO markdown
- NO comments
- NO extra text

----------------------------------------

VALID OUTPUT FORMAT ONLY:

{{"tool":"sql","confidence":95}}

OR

{{"tool":"rag","confidence":90}}


OR

{{"tool":"web","confidence":90}}

----------------------------------------------------------------

FALLBACK RULE:

- If information requires latest/live/current internet data
  → choose "web"

- If information exists in uploaded documents
  → choose "rag"

- If information belongs to academic database
  → choose "sql"

-----------------------------------------------------------------

INVALID OUTPUT EXAMPLES:
- Here is your answer: {...}
- ```json {...}```
- tool: sql

----------------------------------------

Question:
{question}
"""

    response = client.chat.completions.create(
        model="llama-3.1-8b-instant",
        temperature=0,
        messages=[
            {
                "role": "system",
                "content": "Return ONLY valid JSON."
            },
            {
                "role": "user",
                "content": prompt
            }
        ]
    )
    log_time("PLANNER", start)

    import json

    try:
        content = response.choices[0].message.content.strip()

        print("RAW PLANNER:", content)

        # extract json safely
        match = re.search(r'\{[^{}]*\}', content)

        if match:
            content = match.group(0)

        data = json.loads(content)

        return data

    except Exception as e:

        print("⚠️ Routing failed:", e)

        return {
            "tool": "rag",
            "confidence": 0
        }
        
# ---------------- FINAL FORMATTER ----------------
def final_formatter(question, raw_answer):

    #  STEP 3 (ADD THIS HERE)
    if not raw_answer or "No exact information" in str(raw_answer) or "No data" in str(raw_answer):
        return raw_answer

    try:
        prompt = f"""
You are a STRICT data formatter.

IMPORTANT:
You are given DATA from a database.
This data is FINAL and COMPLETE.

Each line in DATA represents ONE COMPLETE ITEM.

IMPORTANT:
- Always generate output in English
- Do NOT use any other language


YOUR JOB:
- ONLY reformat the data
- DO NOT add any new items
- DO NOT remove any items
- DO NOT modify any values
- DO NOT generate examples
- DO NOT assume missing data

STRICT RULES:
- The number of output rows MUST be EXACTLY equal to input rows
- Each input row → exactly one output row
- If 1 row is given → output ONLY 1 row
- NEVER create extra rows
- DO NOT split a line into multiple parts
- DO NOT break sentences into words
- DO NOT tokenize or separate words
- Each input line = exactly ONE output item

- DO NOT add new items
- DO NOT remove items
-Treat each line as atomic (cannot be split)

OUTPUT FORMAT:
1. full line
2. full line

NO EXTRA TEXT.
NO HEADINGS.
NO EXPLANATION.

DATA:
{raw_answer}


OUTPUT:
"""
        client = get_client()
        response = client.chat.completions.create(
            model="llama-3.1-8b-instant",
            temperature=0,
            messages=[{"role": "user", "content": prompt}]
        )

        return response.choices[0].message.content.strip()

    except:
        return raw_answer


def deduplicate_sql_output(text):
    lines = text.split("\n")
    seen = set()
    result = []

    for line in lines:
        clean = line.strip()

        if clean and clean not in seen:
            seen.add(clean)
            result.append(clean)

    return "\n".join(result)
#-----------------validate output-------------

def validate_output(raw, formatted):

    raw_lines = [line for line in raw.split("\n") if line.strip()]
    formatted_lines = [line for line in formatted.split("\n") if line.strip()]

    # If LLM removed rows → reject
    if len(formatted_lines) < len(raw_lines):
        print("⚠️ LLM DROPPED ROWS → reverting to raw output")
        return raw

    return formatted

def generate_csv(df):
    try:
        folder = "reports"
        os.makedirs(folder, exist_ok=True)

        filename = f"report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
        path = os.path.join(folder, filename)

        df.to_csv(path, index=False)

        return filename

    except Exception as e: 
        return f"CSV generation failed: {str(e)}"


#new
def get_main_menu():

    return {
        "text":
"""
🤖 *AI Knowledge Assistant*

Please choose an option:

1️⃣ Department Details
2️⃣ Course Details
3️⃣ Faculty Details
4️⃣ Lecture Details
5️⃣ Ask Any Question

Reply with the number.
""",
        "options": []
    }

def get_navigation_text():

    return """
━━━━━━━━━━━━━━
⬅️ Type BACK
🏠 Type MENU
💬 Type ASK
❌ Type EXIT
━━━━━━━━━━━━━━
"""
def rewrite_followup_question(question, memory):

    try:

        q = question.lower()

        entities = memory.get("active_entities", [])

        if not entities:
            return question

        latest_entity = entities[0]["name"]

        followup_words = [
            "him",
            "her",
            "his",
            "their",
            "them",
            "that company",
            "that person",
            "he",
            "she",
            "family",
            "net worth",
            "wife",
            "father",
            "mother",
            "brother",
            "sister",
            "children",
            "son",
            "daughter"
        ]

        if any(word in q for word in followup_words):

            if latest_entity.lower() not in q:

                question = re.sub(
                    r"\bhim\b|\bher\b|\bthem\b|\bhe\b|\bshe\b",
                    latest_entity,
                    question,
                    flags=re.IGNORECASE
                )

        return question

    except Exception as e:

        print("FOLLOWUP REWRITE ERROR:", e)

        return question


def update_memory(session, question, answer, tool, entities):

    try:

        memory = session["user_memory"]

        # ACTIVE
        memory["active_entities"] = entities

        # LAST TOOL
        memory["last_tool"] = tool
        
        memory["last_topic"] = question

        # LAST RESPONSE
        memory["last_response"] = answer

        # RECENT QUESTIONS
        memory["recent_questions"].append(question)

        if len(memory["recent_questions"]) > 10:
            memory["recent_questions"] = memory["recent_questions"][-10:]

        # RECENT ANSWERS
        memory["recent_answers"].append(answer[:1000])

        if len(memory["recent_answers"]) > 10:
            memory["recent_answers"] = memory["recent_answers"][-10:]

        # GLOBAL ENTITY MEMORY
        existing = {
            e["name"].lower()
            for e in memory["conversation_entities"]
        }

        for e in entities:

            if e["name"].lower() not in existing:

                memory["conversation_entities"].append(e)

        # ACTIVE TOPIC
        if entities:
            memory["active_topic"] = entities[0]["name"]

    except Exception as e:

        print("MEMORY UPDATE ERROR:", e)
        
        
# =========================================================
# CONTEXT RESOLVER
# =========================================================

def resolve_context(question, session):

    try:

        memory = session.get("user_memory", {})

        q = question.lower()

        active_entities = memory.get("active_entities", [])

        recent_questions = memory.get("recent_questions", [])

        recent_answers = memory.get("recent_answers", [])

        # FOLLOWUP WORDS
        followup_words = [
            "him",
            "her",
            "his",
            "their",
            "them",
            "he",
            "she",
            "that person",
            "that company",
            "that actor",
            "that movie",
            "family",
            "wife",
            "father",
            "mother",
            "children",
            "net worth",
            "age",
            "career",
            "movies",
            "it",
            "this",
            "that",
            "example",
            "example of it",
            "syntax",
            "explain more",
            "give example",
            "sample program"
        ]

        # IF FOLLOWUP QUESTION
        if any(word in q for word in followup_words):

            # ENTITY FOLLOWUPS
            if active_entities:

                latest_entity = None

                for entity in active_entities:

                    if isinstance(entity, dict) and entity.get("name"):

                        latest_entity = entity["name"]
                        break

                if latest_entity:

                    question = re.sub(
                        r"\bhim\b|\bher\b|\bthem\b|\bhe\b|\bshe\b|\bhis\b",
                        latest_entity,
                        question,
                        flags=re.IGNORECASE
                    )

            # TOPIC FOLLOWUPS
            elif memory.get("last_tool") == "rag":

                last_topic = memory.get("last_topic")

                if last_topic:

                    question = (
                        f"{question} regarding {last_topic}"
                    )



        return question

    except Exception as e:

        print("CONTEXT RESOLUTION ERROR:", e)

        return question


# ---------------- MAIN ----------------
def ask_question(question, history_context=None,role='user',chat_history=None,session=None,channel= "web"):
    
    pre_generated_sql = None
    
    # 🚫 BLOCK EMAIL REQUESTS
    if role != "admin":
        if any(word in question.lower() for word in ["email", "mail id", "gmail", "email id"]):
            return "🔒 Email information is restricted for privacy reasons."
    
    try:
        total_start = time.time()
        print("\n USER:", question)
        
        # =========================
        # MEMORY ACCESS
        # =========================

        memory = session.get("user_memory", {})
        
        

        active_entities = memory.get("active_entities", [])

        active_entity_type = memory.get("active_entity_type")

        last_tool = memory.get("last_tool")

        last_topic = memory.get("last_topic")
        
        report_requested = is_report_request(question)

        # =========================
        # LANGUAGE PIPELINE
        # =========================

        lang_start = time.time()

        language_data = process_language_pipeline(question)

        translated_q = language_data["english_question"]

        lang = language_data["output_language"]

        lang_end = time.time()

        print(f"⏱️ LANGUAGE PIPELINE: {lang_end - lang_start:.2f} sec")

        chat_lang = lang

        if session is not None:
            session["language"] = lang


        # =========================
        # SPELL CORRECTION TIMER
        # =========================
        spell_start = time.time()

        translated_q = smart_spell_correct(translated_q)
        
        translated_q = rewrite_followup_question(
            translated_q,
            session.get("user_memory", {})
        )
        translated_q = resolve_context(
            translated_q,
            session
        )
        
        print("FINAL CONTEXT QUESTION:", translated_q)
        
        # ---------------- CONTEXT RESOLUTION ----------------

        try:

            q_lower = translated_q.lower()

            if "them" in q_lower or "those" in q_lower:

                last_entity_type = session.get("last_entity_type")

                last_entities = session.get("last_entities", [])

                # FACULTY CONTEXT
                if last_entity_type == "faculty" and last_entities:

                    faculty_text = ", ".join(last_entities[:15])

                    translated_q = (
                        f"{translated_q} for faculty {faculty_text}"
                    )

                    print("✅ CONTEXT RESOLVED:", translated_q)

        except Exception as e:
            print("CONTEXT RESOLUTION ERROR:", e)
        
        #translated_q = rewrite_followup_question(
            #translated_q,
            #chat_history
        #)

        spell_end = time.time()

        print(f"⏱️ SPELL CORRECTION: {spell_end - spell_start:.2f} sec")

        if history_context is None:
            history_context = build_history_context(chat_history)
            
            
            
        # ---------------- CONTEXT HANDLING ----------------

        web_context_question = translated_q

        if history_context:

            web_context_question = f"""
        Previous conversation:

        {history_context}

        Current user question:
        {translated_q}

        Understand references like:
        - him
        - her
        - there
        - that place
        - that team
        - that company

        ONLY use previous context if needed.
        """
            
        # ---------------- PLAN (SAFE + CLEAN ROUTING) ----------------
        plan = {
            "tool": "web",
            "confidence": 0
        }
        
        try:

            key = translated_q.lower()

            if key in PLAN_CACHE:
                print("⚡ PLAN CACHE HIT")
                plan_data = PLAN_CACHE[key]

            else:
                plan_data = create_plan(translated_q)
                PLAN_CACHE[key] = plan_data

            if isinstance(plan_data, dict):
                plan.update(plan_data)

        except Exception as e:

            print("⚠️ Planner crashed:", e)
            
        if plan["confidence"] < 60:

            # ONLY fallback if planner weak
            q_lower = translated_q.lower()

            sql_keywords = [
                "faculty",
                "department",
                "course",
                "lecture",
                "teacher",
                "professor",
                "civil",
                "mechanical",
                "computer",
                "electrical",
                "physics",
                "engineering",
                "assigned",
                "duration"
            ]

            rag_keywords = [
                "swayam",
                "prabha",
                "swayam prabha",
                "channel",
                "channels",
                "dth",
                "gsat",
                "nptel",
                "educational tv",
                "broadcast",
                "broadcasting",    
                
                # C programming
                "pointer",
                "pointers",
                 "array",
                "arrays",
                "loop",
                "loops",
                "printf",
                "scanf",
                "function",
                "functions",
                "recursion",
                "structure",
                "union",
                "malloc",
                "calloc",
                "programming",
                "c language",
                "syntax"
            ]
            plan = {
                "tool": None,
                "confidence": 0
            }       
                
            if any(k in q_lower for k in sql_keywords):
                plan["tool"] = "sql"

            elif any(k in q_lower for k in rag_keywords):
                plan["tool"] = "rag"

            else:
                plan["tool"] = "web"
                
        print("🤖 Plan:", plan)

    
        result = None
        final= None
        # ---------------- TOOL EXECUTION ----------------

        # CASE 1: SQL
        if plan["tool"] == "sql":
            
            pre_generated_sql = generate_sql(translated_q)
            
            # ✅ REPORT MODE
            if report_requested:

                sql_result = run_sql_query(
                    pre_generated_sql,
                    return_df=True,
                    is_flow=True,
                    role=role
                )

                if sql_result is None or isinstance(sql_result, str):

                    log_time("TOTAL RESPONSE TIME", total_start)

                    return "No matching records found in database."

                df = sql_result["df"]

                file_name = generate_csv(df)

                preview_df = df.head(5)

                preview = format_sql_output(
                    preview_df,
                    role=role
                )

                # SAFETY
                if not isinstance(preview, str):
                    preview = str(preview)

                download_link = f"/download-report?file={file_name}"

                # ✅ ADD THIS HERE
                log_time("TOTAL RESPONSE TIME", total_start)

                return {
                    "text":preview,
                    "download_url": download_link,
                    "options": ["BACK", "MENU", "ASK", "EXIT"]
                }
                

            #  NORMAL MODE
            else:
                if not pre_generated_sql:

                    return {
                        "answer": "Unable to generate SQL query."
                    }

                sql_result = run_sql_query(
                    pre_generated_sql,
                    return_df=True,
                    is_flow=True,
                    role=role
                )

                if isinstance(sql_result, str):
                    return sql_result

                df_memory = sql_result["df"]

                result = sql_result["formatted"]

                # ---------------- SAVE CONTEXT MEMORY ----------------

                try:

                    cols = [c.lower() for c in df_memory.columns]

                    # FACULTY MEMORY
                    if "fac_name" in cols:

                        session["last_entity_type"] = "faculty"

                        session["last_entities"] = (
                            df_memory["fac_name"]
                            .dropna()
                            .tolist()
                        )

                    # COURSE MEMORY
                    elif "course_name" in cols:

                        session["last_entity_type"] = "course"

                        session["last_entities"] = (
                            df_memory["course_name"]
                            .dropna()
                            .tolist()
                        )

                except Exception as e:
                    print("MEMORY SAVE ERROR:", e)
                

                if result is None:
                    return "No matching records found in database."

                final = result

        # CASE 2: RAG
        elif plan["tool"] == "rag":

            result = run_rag_query(
                translated_q,
                history_context,
                chat_history
            )

            # ✅ SUCCESS
            if (
                result
                and result.strip() != ""
                and not result.strip().lower().startswith("information not found")
            ):

                final = result

            else:

                final = (
                    result
                    if result
                    else "Information not found in document."
                )

            
        # CASE 3: WEB
        elif plan["tool"] == "web":

            web_result = run_web_search(translated_q)

            answer = web_result["answer"]

            sources = web_result["source"]

            
            # WHATSAPP + WEB SAFE LINKS

            if sources:
                source_links = "\n\n🌐 Sources:\n"
                for i, url in enumerate(sources):
                    source_links += f"🔗 Source {i+1}: {url}\n"
                final = answer + source_links
            else:
                final = answer
                    
        # ---------------- FINAL SAFETY ----------------

        if final is None:
            final = "No response generated."            
    
        # ---------------- HISTORY ----------------
        # STORE ONLY FREE CHAT
        if chat_history is not None:

            skip_history_keywords = [
                "start",
                "main menu",
                "back",
                "exit"
            ]

            lower_q = question.lower()

            is_menu_click = any(
                k in lower_q
                for k in skip_history_keywords
            )

            if not is_menu_click:

                chat_history.append({
                    "user": question,
                    "bot": final
                })

                # KEEP ONLY LAST 8 CHATS
                chat_history[:] = chat_history[-8:]
            

        # =========================
        # SAFE FINAL TRANSLATION
        # =========================

        # Translate ONLY if needed
        if lang != "en":

            # SAVE HTML LINKS
            html_blocks = re.findall(r'<a.*?</a>', final)

            placeholders = {}

            protected_final = final

            # REPLACE HTML WITH PLACEHOLDERS
            for i, block in enumerate(html_blocks):

                placeholder = f"__HTML_BLOCK_{i}__"

                placeholders[placeholder] = block

                protected_final = protected_final.replace(
                    block,
                    placeholder
                )

            # TRANSLATE SAFE TEXT
            protected_final = translate_to_user(
                protected_final,
                lang
            )

            # RESTORE HTML
            for placeholder, block in placeholders.items():

                protected_final = protected_final.replace(
                    placeholder,
                    block
                )

            final = protected_final
            
        # =========================
        # MEMORY UPDATE
        # =========================

        entities = extract_entities(translated_q)

        if not entities:
            entities = extract_entities(final)

        update_memory(
            session=session,
            question=question,
            answer=final,
            tool=plan["tool"],
            entities=entities
        )

        # =========================
        # MARKDOWN → HTML (ONLY WEB)
        # =========================

        if channel == "web":

            final = markdown.markdown(
                final,
                extensions=["tables"]
            )

        log_time("TOTAL RESPONSE TIME", total_start)

        return final

    except Exception as e:
        print(" FULL ERROR:\n", traceback.format_exc())
        return f"Error: {str(e)}"


# ---------------- DATA FETCHERS ----------------
def get_departments():
    try:
        query = "SELECT DISTINCT dept_name FROM office_detail2.department"

        with engine.connect() as conn:
            result = conn.execute(text(query))
            rows = result.fetchall()

        return [row[0] for row in rows]

    except Exception as e:
        print("Dept fetch error:", e)
        return []

def get_courses():
    try:
        query = "SELECT DISTINCT course_name FROM office_detail1.courses"

        with engine.connect() as conn:
            result = conn.execute(text(query))
            rows = result.fetchall()

        return [row[0] for row in rows]

    except Exception as e:
        print("Course fetch error:", e)
        return []

def get_faculty():
    try:
        query = "SELECT DISTINCT fac_name FROM office_detail1.faculty"

        with engine.connect() as conn:
            result = conn.execute(text(query))
            rows = result.fetchall()

        return [row[0] for row in rows]

    except Exception as e:
        print("Faculty fetch error:", e)
        return []

def get_lectures():
    try:
        query = "SELECT DISTINCT lecture_name FROM office_detail5.raw_lecture_upload"

        with engine.connect() as conn:
            result = conn.execute(text(query))
            rows = result.fetchall()

        return [row[0] for row in rows]

    except Exception as e:
        print("Lecture fetch error:", e)
        return []

def resolve_menu_selection(user_input, options):

    try:

        # NUMBER INPUT
        if user_input.strip().isdigit():

            index = int(user_input.strip()) - 1

            if 0 <= index < len(options):

                return options[index]

        # DIRECT TEXT INPUT
        return user_input

    except:
        return user_input

 
def handle_flow(user_input,role='user',session=None, user_state=None, chat_history=None, channel="web"):
    
    print("DEBUG user_state BEFORE:", user_state)
    print("DEBUG chat_history BEFORE:", chat_history)

    # FORCE SAFETY

    if session is None:
        session = get_user_session("default_session")

    if user_state is None:
        user_state = session.get("user_state", {})

    if chat_history is None:
        chat_history = session.get("chat_history", [])
        
    clean_input = (
        user_input.lower()
        .replace("🏠", "")
        .replace("💬", "")
        .replace("❌", "")
        .strip()
    )   
    
    # =========================
    # GLOBAL NAVIGATION NORMALIZER
    # =========================

    # BACK COMMANDS
    if clean_input in [
        "back",
        "⬅ back",
        "⬅️ back",
        "b"
    ]:
        user_input = "BACK"

    # MAIN MENU COMMANDS
    elif clean_input in [
        "menu",
        "main menu",
        "m"
    ]:
        user_input = "MENU"

    # ASK QUESTION COMMANDS
    elif clean_input in [
        "ask",
        "ask other question",
        "a"
    ]:
        user_input = "ASK"

    # EXIT COMMANDS
    elif clean_input in [
        "exit",
        "e"
    ]:
        user_input = "EXIT"
    
    #  GREETING HANDLER (TOP PRIORITY)
    if user_input.lower().strip() in ["hi", "hii", "hello", "hey", "start"]:
        user_state["last_options_level"] = None  
        user_state["mode"] = "menu"
        user_state["level"] = "main"
        user_state["history"] = []
        return get_main_menu()
    
    # 🚀 FREE TEXT MODE
    if (user_state.get("mode") == "free_text"and user_input not in ["BACK", "MENU", "EXIT"]):

        user_state["last_options_level"] = None

        result = ask_question(
            user_input,
            role=role,
            chat_history=chat_history,
            session=session,
            channel=channel
        )

        # HANDLE REPORT RESPONSE
        if isinstance(result, dict):

            text = result.get("text", "")

            if result.get("download_url"):
                text += f"\n\n📥 Download Report:\n{result['download_url']}"

            text += """

        ━━━━━━━━━━━━━━
        🏠 Type MENU
        ❌ Type EXIT
        ━━━━━━━━━━━━━━
        """

            return {
                "text": text,
                "options": ["MENU", "EXIT"]
            }

        # NORMAL TEXT RESPONSE
        if isinstance(result, dict):
            return result

        return {
            "text": str(result) + """

        ━━━━━━━━━━━━━━
        🏠 Type MENU
        ❌ Type EXIT
        ━━━━━━━━━━━━━━
        """,
            "options": ["MENU", "EXIT"]
    }
        
    
    # ---------------- BACK HANDLER ----------------
    if user_input == "BACK":
        user_state["mode"] = None

        #  FIX: result → options menu (STOP HERE, DO NOT RECALL)
        if user_state.get("last_options_level"):
            level = user_state["last_options_level"]
            user_state["level"] = level
            user_state["last_options_level"] = None

            #  directly return correct options screen
            if level == "department_options":
                dept = user_state.get("selected_department")
                return {
                    "text": f"What do you want about {dept}?",
                    "options": [" Courses", "Faculty", " Lectures", "BACK"]
                }

            elif level == "course_options":
                course = user_state.get("selected_course")
                return {
                    "text": f"What do you want about {course}?",
                    "options": [" Lectures", " Course Details", " Faculty", " Department", "BACK"]
                }

            elif level == "lecture_options":
                lecture = user_state.get("selected_lecture")
                return {
                    "text": f"What do you want about {lecture}?",
                    "options": [" Duration", " Lecture Link", " Faculty", "BACK"]
                }

            elif level == "faculty_options":
                faculty = user_state.get("selected_faculty")
                return {
                    "text": f"What do you want about {faculty}?",
                    "options": [" Department", " Courses", " Personal Details", "BACK"]
                }

        #  NORMAL BACK FLOW (unchanged)
        if user_state["history"]:
            prev = user_state["history"].pop()
            user_state["level"] = prev

            if prev == "main":
                return get_main_menu()

            elif prev == "department":
                user_state["selected_department"] = None
                return {"text": "Select Department", "options": get_departments()+ ["BACK"]}

            elif prev == "course":
                user_state["selected_course"] = None
                return {"text": "Select Course", "options": get_courses()+ ["BACK"]}

            elif prev == "lecture":
                user_state["selected_lecture"] = None
                return {"text": "Select Lecture", "options": get_lectures()+ ["BACK"]}

            elif prev == "faculty":
                user_state["selected_faculty"] = None
                return {"text": "Select Faculty", "options": get_faculty()+ ["BACK"]}

        return get_main_menu()
    
    # ---------------- MAIN MENU BUTTONS ----------------
   
    if user_input == "MENU":

        # RESET FREE TEXT MODE
        user_state["mode"] = "menu"

        user_state["last_options_level"] = None
        user_state["level"] = "main"
        user_state["history"] = []
        
        user_state["selected_department"] = None
        user_state["selected_course"] = None
        user_state["selected_faculty"] = None
        user_state["selected_lecture"] = None

        return get_main_menu()

    if user_input == "ASK":

        user_state["mode"] = "free_text"
        user_state["level"] = None
        user_state["last_options_level"] = None

        return {
            "text": "Ask your question freely 🙂",
            "options": ["MENU", "EXIT"]
        }

    if user_input == "EXIT":
        
        user_state["mode"] = None
        # ✅ RESET EVERYTHING
        user_state["mode"] = "menu"
        user_state["level"] = "main"
        user_state["history"] = []
        user_state["last_options_level"] = None
        user_state["selected_department"] = None
        user_state["selected_course"] = None
        user_state["selected_faculty"] = None
        user_state["selected_lecture"] = None

        return {
            "text": "Thank you 🙏, type 'hii' to restart menu",
            "end": True
        }


    # ---------------- MAIN MENU ----------------
    if user_state["level"] == "main":

        # 🚀 NEW: allow free text directly from main menu
        if (
            not user_input.strip().startswith(("1", "2", "3", "4", "5"))
            and user_input not in ["BACK", "MENU", "ASK", "EXIT"]
        ):
            result = ask_question(
                user_input,
                role=role,
                chat_history=chat_history ,
                session=session
            )

            if isinstance(result, dict):
                return result

            return {
                "text": str(result) + """

            ━━━━━━━━━━━━━━
            🏠 Type MENU
            ❌ Type EXIT
            ━━━━━━━━━━━━━━
            """,
                "options": ["MENU", "EXIT"]
            }

        #menu logic below

        user_state["mode"] = None

        if user_input.startswith("1"):
            user_state["history"].append("main")
            user_state["level"] = "department"

            return {
                "text": "Select Department",
                "options": get_departments() + ["BACK"]
            }

        elif user_input.startswith("2"):
            user_state["history"].append("main")
            user_state["level"] = "course"

            return {
                "text": "Select Course",
                "options": get_courses() + ["BACK"]
            }

        elif user_input.startswith("3"):
            user_state["history"].append("main")
            user_state["level"] = "faculty"

            return {
                "text": "Select Faculty",
                "options": get_faculty() + ["BACK"]
            }

        elif user_input.startswith("4"):
            user_state["history"].append("main")
            user_state["level"] = "lecture"

            return {
                "text": "Select Lecture",
                "options": get_lectures() + ["BACK"]
            }

        elif user_input.startswith("5"):

            user_state["mode"] = "free_text"
            user_state["level"] = None

            return {
                "text": "Ask your question freely 🙂"
            }

        #elif "Exit" in user_input.lower():
         #   return {"text": "Thank you 🙏 , type 'hii' to restart", "end": True}

    # ---------------- DEPARTMENT FLOW ----------------
    elif user_state["level"] in ["department", "department_options"]:

        if user_state["level"] == "department":

            if not user_input.strip().isdigit():

                result = ask_question(
                    user_input,
                    role=role,
                    chat_history=chat_history,
                    session=session,
                    channel=channel
                )

                if isinstance(result, dict):
                    return result

                return {
                "text": str(result) + """

                ━━━━━━━━━━━━━━
                🏠 Type MENU
                ❌ Type EXIT
                ━━━━━━━━━━━━━━
                """,
                    "options": ["MENU", "EXIT"]
                }

            departments = get_departments()

            selected_value = resolve_menu_selection(
                user_input,
                departments
            )

            user_state["history"].append("department")
            user_state["level"] = "department_options"

            user_state["selected_department"] = selected_value

            return {
                "text": f"What do you want about {selected_value}?",
                "options": ["Courses", "Faculty", "Lectures", "BACK"]
            }

        dept = user_state["selected_department"]

        if user_input.startswith("1"):
            query = f"SELECT DISTINCT c.course_name FROM office_detail1.courses c JOIN office_detail2.department d ON c.dept_id = d.ID WHERE d.dept_name LIKE '%{dept}%'"
            result = run_sql_query(query, is_flow=True,role=role)

        elif user_input.startswith("2"):
            query = f"SELECT DISTINCT f.fac_name FROM office_detail1.faculty f JOIN office_detail2.department d ON f.fac_dept_id = d.ID WHERE d.dept_name LIKE '%{dept}%'"
            result = run_sql_query(query, is_flow=True,role=role)

        elif user_input.startswith("3"):
            query = f"SELECT DISTINCT rl.lecture_name FROM office_detail5.raw_lecture_upload rl JOIN office_detail3.course_faculty_map cfm ON rl.course_faculty_id = cfm.ID JOIN office_detail1.courses c ON cfm.course_id = c.ID JOIN office_detail2.department d ON c.dept_id = d.ID WHERE d.dept_name LIKE '%{dept}%'"
            result = run_sql_query(query, is_flow=True,role=role)

        else:
            return {"text": "Invalid option"}

        # REPORT SUPPORT INSIDE FLOW
        if is_report_request(user_input):

            sql_result = run_sql_query(
                query,
                return_df=True,
                is_flow=True,
                role=role
            )

            if sql_result is None or isinstance(sql_result, str):
                return {"text": "No data found"}

            df = sql_result["df"]

            file_name = generate_csv(df)

            preview_df = df.head(5)

            preview = format_sql_output(
                preview_df,
                role=role
            )

            download_link = f"/download-report?file={file_name}"

            return {
                "text":preview,
                "download_url": download_link,
                "options": ["BACK", "MENU", "ASK", "EXIT"]
            }
            

        # NORMAL FLOW
        #result = run_sql_query(query, is_flow=True)
        user_state["last_options_level"] = user_state["level"]
        return {
            "text": result + "\n" + get_navigation_text(),
            "options": ["BACK", "MENU", "ASK", "EXIT"]
        }

    # ---------------- COURSE FLOW ----------------
    elif user_state["level"] in ["course", "course_options"]:

        if user_state["level"] == "course":

            if not user_input.strip().isdigit():

                result = ask_question(
                    user_input,
                    role=role,
                    chat_history=chat_history,
                    session=session,
                    channel=channel
                )

                if isinstance(result, dict):
                    return result

                return {
                "text": str(result) + """

                ━━━━━━━━━━━━━━
                🏠 Type MENU
                ❌ Type EXIT
                ━━━━━━━━━━━━━━
                """,
                    "options": ["MENU", "EXIT"]
                }

            courses = get_courses()

            selected_value = resolve_menu_selection(
                user_input,
                courses
            )

            user_state["history"].append("course")
            user_state["level"] = "course_options"

            user_state["selected_course"] = selected_value

            return {
                "text": f"What do you want about {selected_value}?",
                "options": [
                    "Lectures",
                    "Course Details",
                    "Faculty",
                    "Department",
                    "BACK"
                ]
            }

        course = user_state["selected_course"]

        if user_input.startswith("1"):
            query = f"SELECT DISTINCT rl.lecture_name FROM office_detail5.raw_lecture_upload rl JOIN office_detail3.course_faculty_map cfm ON rl.course_faculty_id = cfm.ID JOIN office_detail1.courses c ON cfm.course_id = c.ID WHERE c.course_name LIKE '%{course}%'"

        elif user_input.startswith("2"):
            query = f"SELECT c.course_name, c.course_code FROM office_detail1.courses c WHERE c.course_name LIKE '%{course}%'"

        elif user_input.startswith("3"):
            query = f"SELECT DISTINCT f.fac_name FROM office_detail3.course_faculty_map cfm JOIN office_detail1.courses c ON cfm.course_id = c.ID JOIN office_detail1.faculty f ON cfm.primary_faculty = f.ID WHERE c.course_name LIKE '%{course}%'"

        elif user_input.startswith("4"):
            query = f"SELECT DISTINCT d.dept_name FROM office_detail1.courses c JOIN office_detail2.department d ON c.dept_id = d.ID WHERE c.course_name LIKE '%{course}%'"

        else:
            return {"text": "Invalid option"}

        
        # REPORT SUPPORT INSIDE FLOW
        if is_report_request(user_input):

            sql_result = run_sql_query(
                query,
                return_df=True,
                is_flow=True,
                role=role
            )

            if sql_result is None or isinstance(sql_result, str):
                return {"text": "No data found"}

            df = sql_result["df"]

            file_name = generate_csv(df)

            preview_df = df.head(5)

            preview = format_sql_output(
                preview_df,
                role=role
            )

            download_link = f"/download-report?file={file_name}"

            return {
                "text":preview,
                "download_url": download_link,
                "options": ["BACK", "MENU", "ASK", "EXIT"]
            }

        # NORMAL FLOW
        result = run_sql_query(query, is_flow=True,role=role)
        #user_state["history"].append(user_state["level"])
        user_state["last_options_level"] = user_state["level"]
        return {
            "text": result + "\n" + get_navigation_text(),
            "options": ["BACK", "MENU", "ASK", "EXIT"]
        }

    # ---------------- LECTURE FLOW ----------------
    elif user_state["level"] in ["lecture", "lecture_options"]:

        if user_state["level"] == "lecture":

            # FREE TEXT QUESTION
            if not user_input.strip().isdigit():

                result = ask_question(
                    user_input,
                    role=role,
                    chat_history=chat_history,
                    session=session,
                    channel=channel
                )

                if isinstance(result, dict):
                    return result

                return {
                "text": str(result) + """

                ━━━━━━━━━━━━━━
                🏠 Type MENU
                ❌ Type EXIT
                ━━━━━━━━━━━━━━
                """,
                    "options": ["MENU", "EXIT"]
                }

            lectures = get_lectures()

            selected_value = resolve_menu_selection(
                user_input,
                lectures
            )

            user_state["history"].append("lecture")
            user_state["level"] = "lecture_options"

            user_state["selected_lecture"] = selected_value

            return {
                "text": f"What do you want about {selected_value}?",
                "options": [
                    "Duration",
                    "Lecture Link",
                    "Faculty",
                    "BACK"
                ]
            }

        lecture = user_state["selected_lecture"]

        if user_input.startswith("1"):
            query = f"SELECT rl.duration FROM office_detail5.raw_lecture_upload rl WHERE rl.lecture_name LIKE '%{lecture}%'"

        elif user_input.startswith("2"):
            query = f"SELECT rl.lecture_link FROM office_detail5.raw_lecture_upload rl WHERE rl.lecture_name LIKE '%{lecture}%'"

        elif user_input.startswith("3"):
            query = f"SELECT DISTINCT f.fac_name FROM office_detail5.raw_lecture_upload rl JOIN office_detail1.faculty f ON rl.faculty_id = f.ID WHERE rl.lecture_name LIKE '%{lecture}%'"

        else:
            return {"text": "Invalid option"}

        # REPORT SUPPORT INSIDE FLOW
        if is_report_request(user_input):

            sql_result = run_sql_query(
                query,
                return_df=True,
                is_flow=True,
                role=role
            )

            if sql_result is None or isinstance(sql_result, str):
                return {"text": "No data found"}

            df = sql_result["df"]

            file_name = generate_csv(df)

            preview_df = df.head(5)

            preview = format_sql_output(
                preview_df,
                role=role
            )

            download_link = f"/download-report?file={file_name}"

            return {
                "text":preview,
                "download_url": download_link,
                "options": ["BACK", "MENU", "ASK", "EXIT"]
            }

        # NORMAL FLOW
        result = run_sql_query(query, is_flow=True,role=role)
        #user_state["history"].append(user_state["level"])
        user_state["last_options_level"] = user_state["level"]
        return {
            "text": result + "\n" + get_navigation_text(),
            "options": ["BACK", "MENU", "ASK", "EXIT"]
        }

    # ---------------- FACULTY FLOW ----------------
    elif user_state["level"] in ["faculty", "faculty_options"]:

        if user_state["level"] == "faculty":

            if not user_input.strip().isdigit():

                result = ask_question(
                    user_input,
                    role=role,
                    chat_history=chat_history,
                    session=session,
                    channel=channel
                )

                if isinstance(result, dict):
                    return result

                return {
                "text": str(result) + """

                ━━━━━━━━━━━━━━
                🏠 Type MENU
                ❌ Type EXIT
                ━━━━━━━━━━━━━━
                """,
                    "options": ["MENU", "EXIT"]
                }

            faculty_list = get_faculty()

            selected_value = resolve_menu_selection(
                user_input,
                faculty_list
            )

            user_state["history"].append("faculty")
            user_state["level"] = "faculty_options"

            user_state["selected_faculty"] = selected_value

            return {
                "text": f"What do you want about {selected_value}?",
                "options": [
                    "Department",
                    "Courses",
                    "Personal Details",
                    "BACK"
                ]
            }

        faculty = user_state["selected_faculty"]

        if user_input.startswith("1"):
            query = f"SELECT d.dept_name FROM office_detail1.faculty f JOIN office_detail2.department d ON f.fac_dept_id = d.ID WHERE f.fac_name LIKE '%{faculty}%'"

        elif user_input.startswith("2"):
            query = f"SELECT DISTINCT c.course_name FROM office_detail3.course_faculty_map cfm JOIN office_detail1.faculty f ON cfm.primary_faculty = f.ID JOIN office_detail1.courses c ON cfm.course_id = c.ID WHERE f.fac_name LIKE '%{faculty}%'"

        elif user_input.startswith("3"):

            if role != "admin":
                return {
                    "text": "🔒 Personal details are restricted.",
                    "options": ["BACK", "Menu", "Exit"]
                }

            query = f"SELECT f.fac_name, f.email_id,fac_contact_no FROM office_detail1.faculty f WHERE f.fac_name LIKE '%{faculty}%'"

        else:
            return {"text": "Invalid option"}

        # REPORT SUPPORT INSIDE FLOW
        if is_report_request(user_input):

            sql_result = run_sql_query(
                query,
                return_df=True,
                is_flow=True,
                role=role
            )

            if sql_result is None or isinstance(sql_result, str):
                return {"text": "No data found"}

            df = sql_result["df"]

            file_name = generate_csv(df)

            preview_df = df.head(5)

            preview = format_sql_output(
                preview_df,
                role=role
            )

            download_link = f"/download-report?file={file_name}"

            return {
                "text":preview,
                "download_url": download_link,
                "options": ["BACK", "MENU", "ASK", "EXIT"]
            }

        # NORMAL FLOW
        result = run_sql_query(query, is_flow=True,role=role)
        #user_state["history"].append(user_state["level"])
        user_state["last_options_level"] = user_state["level"]
        return {
            "text": result + "\n" + get_navigation_text(),
            "options": ["BACK", "MENU", "ASK", "EXIT"]
        }
       
# ---------------- RUN ---------------- 
# ✅ PRELOAD VOCAB ON START
load_domain_vocabulary()
if __name__ == "__main__":
    while True:
        q = input("\nAsk: ")
        print("\n🤖", ask_question(q))





