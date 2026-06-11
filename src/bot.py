import asyncio
import logging

from aiogram import Bot, Dispatcher
from aiogram.filters import Command
from aiogram.types import Message

from src.config import TELEGRAM_BOT_TOKEN
from src.agent import AssistantAgent

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(name)s %(levelname)s | %(message)s",
)
log = logging.getLogger("bot")

# Whitelist разрешённых Telegram user_id 
ALLOWED_USERS = {780173366}

# Telegram режет сообщения длиннее 4096 символов
TG_CHUNK_LIMIT = 4000

dp = Dispatcher()
agent = AssistantAgent()

# разделяе большие сообщения
async def send_chunked(m: Message, text: str) -> None:
    if len(text) <= TG_CHUNK_LIMIT:
        await m.answer(text)
        return
    while text:
        if len(text) <= TG_CHUNK_LIMIT:
            await m.answer(text)
            return
        # ищем последний перевод строки в первых TG_CHUNK_LIMIT символах
        cut = text.rfind("\n", 0, TG_CHUNK_LIMIT)
        if cut <= 0:
            cut = TG_CHUNK_LIMIT
        await m.answer(text[:cut])
        text = text[cut:].lstrip()


@dp.message(Command("start"))
async def cmd_start(m: Message) -> None:
    agent.reset(m.chat.id)
    await m.answer(
        "Привет! Я AI-Ассистент по объектам капитального строительства.\n\n"
        "Я помню контекст диалога — можно задавать уточняющие вопросы.\n"
        "Команды: /reset — забыть историю диалога.\n\n"
        "Примеры:\n"
        "• Сколько объектов в Челябинской области?\n"
        "• Какие объекты находятся на стадии СМР?\n"
        "• Покажи объекты, связанные с газоснабжением\n"
        "• Какие работы по школе в мкр 57 отстают от графика?"
    )


@dp.message(Command("reset"))
async def cmd_reset(m: Message) -> None:
    if m.from_user.id not in ALLOWED_USERS:
        return
    agent.reset(m.chat.id)
    await m.answer("История диалога очищена. Начнём с чистого листа.")


@dp.message()
async def handle(m: Message) -> None:
    if not m.text:
        return
    # whitelist по user_id
    if m.from_user.id not in ALLOWED_USERS:
        log.warning("denied user_id=%s username=%s", m.from_user.id, m.from_user.username)
        await m.answer("Доступ к боту ограничен. Обратитесь к администратору.")
        return
    log.info("Q: %s", m.text)
    await m.bot.send_chat_action(m.chat.id, "typing")
    try:
        answer = await asyncio.to_thread(agent.ask, m.chat.id, m.text)
    except asyncio.TimeoutError:
        log.warning("LLM timeout")
        answer = "Сервис временно не отвечает. Попробуйте через минуту."
    except Exception:
        log.exception("agent failure")
        answer = ("Произошла внутренняя ошибка. Попробуйте переформулировать "
                  "вопрос или повторить через минуту.")
    answer = answer.replace("**", "").replace("__", "")
    log.info("A: %s", answer[:200])
    await send_chunked(m, answer)


async def main() -> None:
    bot = Bot(token=TELEGRAM_BOT_TOKEN)
    log.info("Bot starting...")
    await dp.start_polling(bot)


if __name__ == "__main__":
    asyncio.run(main())
