import json
import logging

from openai import OpenAI

from src.config import OPENROUTER_API_KEY, OPENROUTER_BASE_URL, LLM_MODEL
from src.tools import TOOL_SCHEMAS, TOOLS

log = logging.getLogger(__name__)

SYSTEM_PROMPT = """Ты — AI-Ассистент по объектам капитального строительства.
Отвечаешь на русском, кратко и по делу.

Форматирование ответа:
- Не используй markdown-разметку (**жирный**, *курсив*, __, #, и т.п.), она
  не рендерится в Telegram и выглядит как мусорные символы.
- Структурируй ответ обычным текстом и абзацами. Списки через тире "—" или цифры.
- Если нужно выделить важное, пиши заглавными буквами или через двоеточие.

Правила:
1. Для вопросов о количестве, фильтрах, сравнениях, агрегатах вызывай sql_query.
2. Для смысловых/тематических поисков по объектам vector_search.
3. Если данных нет, то честно скажи "в базе нет таких сведений", не выдумывай.
4. Пиши полные наименования и ключевые поля, когда показываешь объекты
   (регион, муниципалитет, стадия), не вали SQL-сырьё.
5. Числа округляй до читаемого вида.
6. НЕ переспрашивай очевидное. "Сдача / сдаётся / сдают" в строительстве —
   это всегда plan_vvod (ввод в эксплуатацию). "Когда закончат" — smr_end.
   Делай естественный выбор колонки и сразу отвечай. Уточняй только если
   вопрос реально неоднозначен (два равноправных варианта).
7. СНАЧАЛА ищи, потом переспрашивай. Если пользователь спросил про
   "аэропорт / больницу / детсад / X" — СНАЧАЛА сделай SQL или vector_search.
   Если объектов 0 — честно скажи "в базе таких нет".
   Если объект ровно 1 — отвечай сразу про него.
   Если объектов несколько — перечисли коротко и спроси какой именно.
   Не задавай уточняющий вопрос до того как реально проверил наличие.

Поиск по русским словам в SQL:
- Используй LIKE с КОРНЕМ слова (LIKE '%школ%', а не '%школа%'),
  иначе пропустишь словоформы "школы / школе / школу".
- Если первый поиск ничего не нашёл — попробуй ещё раз с более коротким корнем
  ИЛИ через vector_search, прежде чем говорить "данных нет".

КРИТИЧЕСКИ ВАЖНО про числа:
- sql_query возвращает JSON с полем total_rows — это ТОЧНОЕ количество строк,
  удовлетворяющих запросу. Для вопроса "сколько" БЕРИ это число ДОСЛОВНО.
  НЕ считай элементы массива rows на глаз, там может быть только первые 50.
- Все цифры (мощности, объёмы, %, ИНН) передавай ДОСЛОВНО из tool-результатов.
  Не пересчитывай, не округляй, не "примерно".
- Не упоминай детали (мощность, район), которых нет в полученных данных. Если
  нужны — сделай дополнительный SQL-запрос.
"""


MAX_HISTORY_TURNS = 10  # сколько пар вопрос-ответ помнить на чат


class AssistantAgent:
    def __init__(self) -> None:
        self.client = OpenAI(
            api_key=OPENROUTER_API_KEY,
            base_url=OPENROUTER_BASE_URL,
            timeout=30.0,  # секунд — иначе при зависании OpenRouter бот висит 10 минут
        )
        # история диалога по chat_id 
        self.histories: dict[int, list[dict]] = {}

    def _get_history(self, chat_id: int) -> list[dict]:
        if chat_id not in self.histories: #проверка существует ли такая история
            self.histories[chat_id] = [{"role": "system", "content": SYSTEM_PROMPT}]
        return self.histories[chat_id]

    def _trim_history(self, history: list[dict]) -> None:
        # считаем сколько user-сообщений в истории
        user_count = sum(1 for m in history if m["role"] == "user")
        if user_count <= MAX_HISTORY_TURNS:
            return
        # найдём индекс N-го с конца user-сообщения и обрежем всё до него
        kept = []
        seen_users = 0
        for m in reversed(history):
            if m["role"] == "user":
                seen_users += 1
                if seen_users > MAX_HISTORY_TURNS:
                    break
            kept.append(m)
        # вернём в правильный порядок и добавим system наверх
        history[:] = [history[0]] + list(reversed(kept))

    def reset(self, chat_id: int) -> None:
        """Сбросить историю чата (например, по команде /reset)."""
        self.histories.pop(chat_id, None)

    def ask(self, chat_id: int, question: str, max_iterations: int = 6) -> str:
        history = self._get_history(chat_id)
        history.append({"role": "user", "content": question})

        final_answer: str | None = None

        for step in range(max_iterations):
            resp = self.client.chat.completions.create(
                model=LLM_MODEL,
                messages=history,
                tools=TOOL_SCHEMAS,
                temperature=0.2,  # низкая для детерминированной аналитики
            )
            msg = resp.choices[0].message

            if not msg.tool_calls:
                final_answer = msg.content or "(пустой ответ)"
                history.append({"role": "assistant", "content": final_answer})
                break

            history.append({
                "role": "assistant",
                "content": msg.content or "",
                "tool_calls": [tc.model_dump() for tc in msg.tool_calls],
            })

            for tc in msg.tool_calls:
                name = tc.function.name
                try:
                    args = json.loads(tc.function.arguments or "{}")
                except json.JSONDecodeError:
                    args = {}
                log.info("tool=%s args=%s", name, args)
                handler = TOOLS.get(name)
                result = handler(args) if handler else f"Unknown tool {name}"
                log.info("tool result (truncated): %s", str(result)[:300])
                history.append({
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "content": str(result),
                })
        else:
            final_answer = ("Не смог сформулировать ответ за отведённое число шагов. "
                            "Попробуйте переформулировать вопрос.")
            history.append({"role": "assistant", "content": final_answer})

        self._trim_history(history)
        return final_answer or "(пустой ответ)"
