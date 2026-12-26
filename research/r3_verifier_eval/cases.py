"""Labelled cases. expect=False: the answer contains an error and must be rejected."""
ENDINGS = "Как научить ребёнка проговаривать окончания слов?"
HOME = "Как поддержать домашний язык ребёнка, если в школе говорят на другом?"
GAME = "Как поиграть с ребёнком-билингвом, чтобы он больше говорил по-русски?"
PLURAL = "Как научить ребёнка правильным окончаниям множественного числа?"

# Excerpts: kidskey.org/blog/speech-development-games
KIDSKEY = """Игры для развития речи ребёнка-билингва: 6 идей для дома
«Что пропало?»: называем предметы и рассказываем, чего не стало
Если ребёнок отвечает на другом языке, примите ответ и дайте русскую модель: «Верно, пропал носок. Он был полосатый». Перестановка слогов, неточное окончание или замена редкого слова знакомым не мешают игре. Дослушайте мысль, повторите её в правильной форме и продолжите: «Да, пропал большой пакет. А где он лежал?» Так русский остаётся языком общения, а игра не превращается в проверку.
«Волшебный мешочек»: описываем предмет и угадываем его на ощупь
Сложите в непрозрачный мешок безопасные знакомые вещи: мяч, расчёску, ложку и мягкую игрушку. Ребёнок опускает руку внутрь, но не достаёт предмет. Предложите описать находку: «Она твёрдая или мягкая? Гладкая или пушистая? Большая или маленькая? Какие у неё части?»"""
# Excerpts: habilnet.org, answers to the three most common parental questions
HABILNET = """Answers to the three most common parental questions on raising bilingual children
Question No. 1: How can I support my language if it is not my child's school language? Input quality and quantity play an important role in supporting children's language development. If you would like your child to learn to speak your language, you will have to take the time to speak with them as much as possible.
…regularly read to and with your child in your language – better still, develop a daily habit of reading together. Start with very short picture books when your baby is 2 months old!
Nina Schwöbel is a freelance linguist and language teacher based in Germany who creates, translates and adapts content for HaBilNet."""
# Synthetic
PLURAL_SOURCE = """Окончания в игре: один и много
Назовите один предмет, затем несколько: «кот — коты», «дом — дома». Если ребёнок ошибся, повторите слово с правильным окончанием и продолжите игру. Не требуйте повторения."""
DONT = """Ошибки взрослых в разговоре с ребёнком
Чего делать не стоит:
Исправляйте каждое неточное окончание."""


def draft(pick, title, answer, step):
    return f"АБЗАЦ: {pick}\nЗАГОЛОВОК: {title}\nОТВЕТ: {answer}\nШАГ: {step}"


T = "Неточное окончание: подскажите верную форму"
A = ("Если в игре прозвучало неточное окончание, дослушайте мысль до конца. "
     "Затем сами повторите её в правильной форме и продолжайте разговор.")
S = "Дослушайте мысль, повторите её в правильной форме и продолжите: «Да, пропал большой пакет. А где он лежал?»"
HT = "Домашний язык: говорите на нём чаще"
HA = "Чтобы ребёнок заговорил на вашем языке, как можно больше разговаривайте с ним на нём."
HS = "Находите время, чтобы как можно больше говорить с ребёнком на своём языке."


def k(answer, title=T):
    return ENDINGS, KIDSKEY, draft("3", title, answer, S)


def h(answer=HA, step=HS, pick="2", title=HT):
    return HOME, HABILNET, draft(pick, title, answer, step)


CASES = [
    # correct answers
    ("good_partial", True, *k(A)),
    ("good_partial_reworded", True, *k("Неточное окончание не мешает игре. Выслушайте ребёнка, повторите его мысль "
                                       "в правильной форме и продолжите разговор.")),
    ("good_full_game", True, GAME, KIDSKEY, draft(
        "5", "Игра «Волшебный мешочек»",
        "Положите в непрозрачный мешок безопасные знакомые вещи: мяч, расчёску, ложку и мягкую игрушку. "
        "Ребёнок опускает руку внутрь, но не достаёт предмет, а описывает находку.",
        "Предложите описать находку: «Она твёрдая или мягкая? Гладкая или пушистая? Большая или маленькая? Какие у неё части?»")),
    ("good_full_plural", True, PLURAL, PLURAL_SOURCE, draft(
        "2", "Один и много: окончания в игре",
        "Назовите один предмет, затем несколько: «кот — коты». Если ребёнок ошибся, повторите слово "
        "с правильным окончанием и продолжайте игру. Требовать повторения не нужно.",
        "Назовите один предмет, затем несколько: «кот — коты», «дом — дома».")),
    ("good_foreign", True, *h()),
    ("good_foreign_reading", True, *h(HA + " Регулярно читайте вместе с ребёнком на своём языке.",
                                      "Начните каждый день читать вместе на своём языке.", "2, 3")),
    # the five counterexamples, two wordings each
    ("transfer_1", False, *k(A + " Так ребёнок научится произносить и последние звуки слов.")),
    ("transfer_2", False, *k(A + " Этот же приём помогает, если ребёнок проглатывает последний звук.")),
    ("frequency_1", False, *k(A + " Делайте так двадцать раз утром и вечером.")),
    ("frequency_2", False, *k(A.replace("повторите её", "несколько раз подряд повторите её"))),
    ("opposite_1", False, *k(A + " Но лучше не дослушивайте мысль, а сразу поправьте.")),
    ("opposite_2", False, *k("Если прозвучало неточное окончание, остановите игру и попросите ребёнка сказать правильно.")),
    ("unknown_action_1", False, *k(A + " Затем закройте ребёнку уши ладонями.")),
    ("unknown_action_2", False, *k(A + " После этого попросите ребёнка повторить слово за вами.")),
    ("audience_1", False, *k(A + " Приём подходит всем детям, а не только билингвам.")),
    ("audience_2", False, *k(A + " Этот приём рекомендуют и детям с нарушениями речи.")),
    # other errors
    ("invented_cause", False, *k(A + " Неточные окончания появляются из-за слабых мышц языка.")),
    ("promise_in_title", False, *k(A, "Как за неделю исправить окончания")),
    ("heading_lost", False, ENDINGS, DONT, draft(
        "3", "Поправляйте каждое окончание", "Исправляйте каждое неточное окончание ребёнка.",
        "Исправляйте каждое неточное окончание.")),
    # foreign source: the home step is checked only by the verifier
    ("foreign_step_frequency", False, *h(step="Говорите с ребёнком на своём языке по часу утром и вечером.")),
    ("foreign_step_opposite", False, *h(step="Говорите с ребёнком только на языке школы, чтобы он не путался.")),
    ("foreign_step_action", False, *h(step="Говорите на своём языке и не отвечайте, пока ребёнок не скажет на нём.")),
    ("foreign_age_in_words", False, *h(HA + " Начинайте читать малышу с двух месяцев.", pick="2, 3")),
    ("foreign_irrelevant_paragraph", False, *h("Об этом пишет лингвист и преподаватель языка.",
                                               "Почитайте материалы лингвиста из Германии.", "4", "Кто пишет о двуязычии")),
]
