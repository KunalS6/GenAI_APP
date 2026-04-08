# 🚀 LLM Chat App (Groq + Gemini Fallback)

A **fast, free, and production-ready ChatGPT-like web app** built using **Streamlit, LangChain, Groq, and Google Gemini**.

---

## ✨ Features

* ⚡ **Ultra-fast responses** using Groq (Llama 3.1)
* 🔁 **Automatic fallback** to Gemini if Groq fails
* 💬 Clean **ChatGPT-like UI**
* 🧠 Uses **LangChain** for prompt chaining
* 🔐 Secure API key handling (.env / Streamlit secrets)
* 🆓 Fully **free-tier compatible**

---

## 🛠️ Tech Stack

* **Frontend:** Streamlit
* **LLM Providers:** Groq, Google Gemini
* **Framework:** LangChain
* **Environment Management:** python-dotenv

---

## 🔄 Model Flow

```
User Input
   ↓
Groq (Primary - Fastest)
   ↓ (if fails)
Gemini (Fallback - Reliable)
   ↓
Response to User
```

---

## 🚨 Error Handling

* Handles API failures gracefully
* Automatically switches models
* Prevents app crashes

---

## 📜 License

This project is open-source and available under the MIT License.

---

## 👨‍💻 Author

**Kunal Samanta**

---

⭐ If you like this project, don’t forget to star the repo!
