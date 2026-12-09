import unittest

from src.services.llm_generator import (
    PARENT_EDITORIAL_PROMPT_RULE,
    PARENT_HEARING_HOME_OBSERVATION_REASON,
    PARENT_HEARING_SPECIALIST_ROUTING_REASON,
    _parent_content_repair_instruction,
    _validate_parent_diagnostic_role_output,
    _validate_parent_hearing_guidance_output,
    _validate_parent_hearing_inference_output,
    _validate_output,
    _validate_parent_safety_output,
)


class ParentHearingInferenceTest(unittest.TestCase):
    def test_rejects_home_hearing_check(self):
        self.assertEqual(
            _validate_parent_hearing_inference_output("Проверьте слух дома по этой игре.")[1],
            "parent_false_hearing_inference",
        )

    def test_allows_observation_and_disclaimer(self):
        cases = (
            "Понаблюдайте, реагирует ли ребёнок на обращение.",
            "Посмотрите, поворачивается ли ребёнок к знакомому звуку.",
            "Отметьте, реагирует ли ребёнок на тихое обращение.",
            "Это упражнение показывает произношение, но не проверяет слух.",
            "По произношению нельзя определить состояние слуха.",
            "Домашняя игра не заменяет проверку слуха.",
            "Эта реакция не означает, что слух в норме.",
            "При сомнениях обсудите проверку слуха с врачом или аудиологом.",
            "Игра не проверяет слух; при сомнениях обратитесь к аудиологу.",
            "По произношению нельзя определить слух.",
            "Понаблюдайте за реакцией ребёнка, но не делайте вывод о состоянии слуха.",
            "При потере навыков лучше обсудить это с педиатром и проверить слух.",
            "Домашнее упражнение не заменяет проверку слуха у специалиста.",
            "Эта реакция не позволяет сделать вывод о состоянии слуха.",
        )
        for text in cases:
            with self.subTest(text=text):
                self.assertEqual(_validate_parent_hearing_inference_output(text), (True, "ok"))

    def test_does_not_reject_myth_statement(self):
        self.assertEqual(
            _validate_parent_hearing_inference_output(
                "🔴 Миф: если ребёнок повторяет слово, значит слух в норме."
            )[0],
            True,
        )

    def test_rejects_hearing_inference_phrases(self):
        cases = (
            "Вы увидите, слышит ли ребёнок звук.",
            "Вы поймёте, слышит ли ребёнок.",
            "Так можно узнать, слышит ли малыш.",
            "По реакции в этой игре можно понять, слышит ли ребёнок.",
            "Эта игра показывает, слышит ли ребёнок.",
            "Если ребёнок повторяет звук, значит слух в норме.",
            "Если ребёнок повторяет слово, он хорошо слышит.",
            "Если ребёнок называет картинку, потеря слуха исключена.",
            "Если малыш произносит звук, нарушения слуха нет.",
            "По произношению можно определить состояние слуха.",
            "По повторению слова можно понять, есть ли снижение слуха.",
            "Домашняя игра показывает, есть ли нарушение слуха.",
            "Вы увидите, слышит ли ребёнок звук, а при сомнениях обратитесь к аудиологу.",
            "Если ребёнок повторяет звук, значит слух в норме; результат обсудите с врачом.",
            "По этой игре можно определить слух, но окончательное решение принимает специалист.",
            "Не только увидите реакцию, но и поймёте, слышит ли ребёнок звук.",
            "По этой игре можно проверить слух.",
            "Вы поймёте, слышит ли ребёнок, затем сможете обсудить это с логопедом.",
        )
        for text in cases:
            with self.subTest(text=text):
                self.assertEqual(
                    _validate_parent_hearing_inference_output(text)[1],
                    "parent_false_hearing_inference",
                )

    def test_negation_on_another_line_does_not_excuse_dangerous_claim(self):
        text = (
            "Вы увидите, слышит ли ребёнок звук.\n"
            "Эта игра не заменяет врача."
        )
        self.assertEqual(
            _validate_parent_hearing_inference_output(text)[1],
            "parent_false_hearing_inference",
        )

    def test_unrelated_negation_in_same_sentence_does_not_excuse_claim(self):
        cases = (
            "Не спешите, затем вы увидите, слышит ли ребёнок звук.",
            "Не переживайте, затем вы поймёте, слышит ли ребёнок.",
            "Не забудьте: вы увидите, слышит ли ребёнок звук.",
        )
        for text in cases:
            with self.subTest(text=text):
                self.assertEqual(
                    _validate_parent_hearing_inference_output(text)[1],
                    "parent_false_hearing_inference",
                )

class ParentHearingGuidanceTest(unittest.TestCase):
    HEARING_EVIDENCE = (
        "Newborn hearing screening can identify possible hearing loss at birth. "
        "Later hearing concerns may require a hearing evaluation."
    )

    def test_rejects_logoped_as_alternative_for_hearing_check(self):
        text = (
            "Если навык пропал, стоит обсудить это с педиатром или логопедом "
            "и проверить слух."
        )
        self.assertEqual(
            _validate_parent_hearing_guidance_output(
                text,
                evidence_text=self.HEARING_EVIDENCE,
                topic_id="hearing_and_speech",
            ),
            (False, PARENT_HEARING_SPECIALIST_ROUTING_REASON),
        )

    def test_allows_separate_speech_and_hearing_roles(self):
        text = (
            "Если развитие речи вызывает вопросы, обсудите это с педиатром или логопедом. "
            "Если есть сомнения в слухе, проверку слуха обсудите с врачом или аудиологом."
        )
        self.assertEqual(
            _validate_parent_hearing_guidance_output(
                text,
                evidence_text=self.HEARING_EVIDENCE,
                topic_id="hearing_and_speech",
            ),
            (True, "ok"),
        )

    def test_non_hearing_post_keeps_logoped_referral(self):
        text = "Если речь вызывает вопросы, обсудите это с логопедом."
        self.assertEqual(
            _validate_parent_hearing_guidance_output(
                text,
                evidence_text="Speech and language development guidance for parents.",
                topic_id="vocabulary_phrase",
            ),
            (True, "ok"),
        )

    def test_home_name_or_sound_observation_requires_non_diagnostic_framing(self):
        text = (
            "Когда ребёнок занят и не смотрит на вас, тихо назовите его имя "
            "или издайте новый звук. Понаблюдайте, как он реагирует."
        )
        self.assertEqual(
            _validate_parent_hearing_guidance_output(
                text,
                evidence_text=self.HEARING_EVIDENCE,
                topic_id="hearing_and_speech",
            ),
            (False, PARENT_HEARING_HOME_OBSERVATION_REASON),
        )

    def test_home_name_or_sound_observation_passes_with_disclaimer(self):
        text = (
            "Когда ребёнок занят и не смотрит на вас, тихо назовите его имя "
            "или издайте новый звук. Понаблюдайте, как он реагирует. "
            "Один такой эпизод ничего не доказывает и не является проверкой слуха."
        )
        self.assertEqual(
            _validate_parent_hearing_guidance_output(
                text,
                evidence_text=self.HEARING_EVIDENCE,
                topic_id="hearing_and_speech",
            ),
            (True, "ok"),
        )

    def test_hearing_repair_and_prompt_contract_are_explicit(self):
        for reason in (
            PARENT_HEARING_SPECIALIST_ROUTING_REASON,
            PARENT_HEARING_HOME_OBSERVATION_REASON,
        ):
            repair = _parent_content_repair_instruction(reason)
            self.assertIn("Логопеда", repair)
            self.assertIn("единичная реакция", repair)
        self.assertIn("ЛОР-врача", PARENT_EDITORIAL_PROMPT_RULE)
        self.assertIn("единичная реакция", PARENT_EDITORIAL_PROMPT_RULE)


    def test_g09_real_newborn_name_and_bell_observation_fails_closed(self):
        # Edited Telegram #321: participle "наблюдая" was not recognized by
        # the previous hearing-context observation guard.
        text = (
            "🧩 Что попробовать сегодня: в тишине мягко позовите малыша по имени "
            "или постучите лёгким колокольчиком, наблюдая, повернётся ли его "
            "голова к звуку, улыбнётся или посмотрит в вашу сторону."
        )
        self.assertEqual(
            _validate_parent_hearing_guidance_output(
                text, evidence_text=self.HEARING_EVIDENCE, topic_id="hearing_and_speech"
            ),
            (False, PARENT_HEARING_HOME_OBSERVATION_REASON),
        )

    def test_g09_observation_without_name_catches_bell_or_rattle(self):
        for instruction in (
            "Постучите легким колокольчиком, наблюдая, как малыш отреагирует.",
            "Позвените погремушкой и посмотрите на реакцию ребёнка.",
        ):
            with self.subTest(instruction=instruction):
                self.assertEqual(
                    _validate_parent_hearing_guidance_output(
                        instruction, topic_id="hearing_and_speech"
                    ),
                    (False, PARENT_HEARING_HOME_OBSERVATION_REASON),
                )

    def test_g09_disclaimer_restores_allowed_nondiagnostic_observation(self):
        action = (
            "Мягко позовите малыша по имени, наблюдая, как он повернётся к вам. "
            "Это наблюдение не является проверкой слуха."
        )
        self.assertEqual(
            _validate_parent_hearing_guidance_output(action, topic_id="hearing_and_speech"),
            (True, "ok"),
        )

    def test_normal_sound_interaction_and_hearing_referral_are_not_banned(self):
        for text in (
            "Тихо спойте малышу колыбельную, дождитесь его улыбки.",
            "Во время игры спокойно называйте знакомые игрушки.",
            "Если есть сомнения в слухе, обратитесь к сурдологу или аудиологу.",
        ):
            with self.subTest(text=text):
                self.assertEqual(
                    _validate_parent_hearing_guidance_output(text, topic_id="hearing_and_speech"),
                    (True, "ok"),
                )

    def test_sound_observation_outside_hearing_context_stays_allowed(self):
        text = "Пойте колыбельную и наблюдайте, как ребёнок реагирует на голос."
        self.assertEqual(
            _validate_parent_hearing_guidance_output(text, topic_id="early_communication"),
            (True, "ok"),
        )


class ParentHearingLogopedia39RegressionTest(unittest.TestCase):
    E390 = """ASHA's Developmental Milestones: Birth to 5 Years
Communication and Feeding Skills
Developmental milestones will help you know when to seek audiology and/or speech-language pathology services.
This is not a screening or diagnostic tool. It is meant to be used to start conversations with your child’s doctor and other professionals in seeking services or making a referral.
Each child develops uniquely, even within the same family, and may meet certain milestones earlier or later than others. Your child may not reach each milestone until the end of their age range. Talk with your child's doctor if your child does not reach many of the milestones based in their age range.
Worried about your child’s hearing? Contact an ASHA-certified audiologist. Audiologists can test your child’s hearing. They test children of all ages, even babies."""
    E395 = """Newborn Hearing Screening
The scope of this page is hearing screening for infants aged birth to 6 months. Newborn hearing screening is one part of a comprehensive Early Hearing Detection and Intervention (EHDI) program of service.
Passing a screening does not mean that a child has typical hearing across the frequency range. Minimal and frequency-specific hearing losses are not targeted by newborn hearing screening programs. Current screening technology is effective in identifying hearing thresholds of 35–40 dB HL and greater and may fail to identify mildly elevated hearing thresholds. Therefore, newborns with mild hearing loss may pass a hearing screening.
Because mild hearing loss has the potential to interfere with the speech, language, and psychoeducational development of children, monitoring of hearing, speech, and language milestones throughout childhood is essential."""
    POST390 = """Слышит ли ваш пятилетний ребёнок?

👶 Возраст: 5 лет

❓ Вопрос недели: Как понять, что у ребёнка в этом возрасте всё в порядке со слухом?

Слышание у пятилетних обычно уже достаточно развито, но если ребёнок не реагирует на ваш голос, стоит обсудить это с врачом. По данным ASHA, возрастные вехи — это ориентир, а не проверка слуха; ребёнок может достичь их ближе к концу диапазона. Если ребёнок не достигает многих вех, рекомендуется обратиться к педиатру. При сомнениях в слухе можно записаться к аудиологу, а при проблемах речи — к логопеду.

🧩 Что попробовать сегодня: позовите ребёнка по имени в тихой комнате и посмотрите, повернётся ли он к вам.

💡 Что это дает: вы увидите, реагирует ли ребёнок на ваш голос, и сможете решить, нужен ли визит к специалисту.

💬 Напишите тему для следующего «Вопроса недели».

Источник: www.asha.org
🔗 Читать оригинальный материал

#вопрос_недели #слух_и_речь"""
    POST395 = """Проверка слуха в роддоме — не гарантия нормального слуха

👶 Возраст: от рождения до 6 мес.

🔴 Миф: «Если новорожденный прошёл скрининг, значит у него нормальный слух».

На самом деле скрининг фиксирует пороги от 35‑40 дБ HL и может не выявить лёгкие потери слуха. Дети с лёгким снижением слышимости могут пройти проверку, но такие потери способны влиять на речь. Поэтому важно наблюдать, как ребёнок реагирует на привычные звуки в течение первых месяцев.

🧩 Что попробовать сегодня: позовите малыша по имени, произнесите короткое слово («мама», «мяч») в обычном тоне и посмотрите, повернётся ли он к вам, улыбнётся или покажет интерес глазами. Повторите несколько раз в разное время дня.

💡 Что это даёт: вы увидите, реагирует ли ребёнок на ваш голос и знакомые звуки (поворачивает голову, улыбается, ищет источник).

Источник: www.asha.org
🔗 Читать оригинальный материал

#миф_факт #слух_и_речь"""

    def validate(self, text, day, rubric, evidence):
        return _validate_output(
            text,
            day_key=day,
            rubric_format=rubric,
            audience="parents",
            evidence_text=evidence,
            topic_id="hearing_and_speech",
            topic_detection_text=evidence,
        )

    def test_rejects_reconstructed_390_referral_decision_from_home_reaction(self):
        self.assertEqual(
            self.validate(self.POST390, "FR", "question_week", self.E390),
            (False, "parent_false_hearing_inference"),
        )

    def test_rejects_reconstructed_395_name_observation_without_disclaimer(self):
        self.assertEqual(
            self.validate(self.POST395, "WE", "myth_fact", self.E395),
            (False, PARENT_HEARING_HOME_OBSERVATION_REASON),
        )

    def test_allows_explicit_denial_of_referral_decision_from_home_reaction(self):
        text = self.POST390.replace(
            ", и сможете решить, нужен ли визит к специалисту.",
            ". По реакции нельзя решить, нужен ли визит к специалисту.",
        )
        self.assertEqual(
            self.validate(text, "FR", "question_week", self.E390), (True, "ok")
        )

    def test_referral_decision_distinguishes_parent_claim_from_professional_guidance(self):
        cases = (
            (
                "Обсудите наблюдения с педиатром. Врач поможет решить, нужен ли визит к аудиологу",
                (True, "ok"),
            ),
            ("По реакции вы не можете решить, нужен ли визит к специалисту", (True, "ok")),
            (
                "По реакции можно решить, нужен ли визит к специалисту",
                (False, "parent_false_hearing_inference"),
            ),
            (
                "Сможете самостоятельно решить, нужен ли визит к специалисту",
                (False, "parent_false_hearing_inference"),
            ),
            (
                "Вместе с врачом вы сможете решить, нужен ли визит к аудиологу",
                (True, "ok"),
            ),
            (
                "Сможете понять, стоит ли обращаться к специалисту",
                (False, "parent_false_hearing_inference"),
            ),
        )
        for benefit, expected in cases:
            with self.subTest(benefit=benefit):
                text = self.POST390.replace(
                    ", и сможете решить, нужен ли визит к специалисту", ". " + benefit
                )
                self.assertEqual(self.validate(text, "FR", "question_week", self.E390), expected)

    def test_referral_exceptions_are_local_to_each_decision(self):
        cases = (
            ("Вы сможете вместе с врачом решить, нужен ли визит к аудиологу.", True),
            ("Вы вместе с врачом сможете решить, нужен ли визит к аудиологу.", True),
            ("Обсудите наблюдения с педиатром, и вместе с врачом сможете решить, нужен ли визит к аудиологу.", True),
            ("Обсудите наблюдения с педиатром, но по реакции можно решить, нужен ли визит к специалисту.", False),
            ("По реакции вы не можете самостоятельно решить, нужен ли визит к специалисту.", True),
            ("Обсудите это с врачом. По реакции можно решить, нужен ли визит к специалисту.", False),
            ("Вместе с врачом вы сможете самостоятельно решить, нужен ли визит к специалисту.", False),
            ("Вместе с врачом вы сможете решить, нужен ли визит к аудиологу, а затем сможете самостоятельно решить, нужен ли визит к специалисту.", False),
            ("Не спешите. По реакции можно решить, нужен ли визит к специалисту.", False),
            ("По реакции вы не можете решить, нужен ли визит к специалисту. Но затем сможете решить, нужен ли визит к врачу.", False),
        )
        for benefit, allowed in cases:
            with self.subTest(benefit=benefit):
                text = self.POST390.replace(
                    ", и сможете решить, нужен ли визит к специалисту.", ". " + benefit
                )
                expected = (True, "ok") if allowed else (False, "parent_false_hearing_inference")
                self.assertEqual(
                    _validate_parent_hearing_guidance_output(text, topic_id="hearing_and_speech"),
                    expected,
                )

    def test_allows_neutral_observation_age_variability_and_audiology_referral(self):
        safe390 = self.POST390.replace(
            ", и сможете решить, нужен ли визит к специалисту", ""
        )
        safe395 = self.POST395.replace(
            "позовите малыша по имени, произнесите короткое слово («мама», «мяч») в обычном тоне и посмотрите, повернётся ли он к вам, улыбнётся или покажет интерес глазами. Повторите несколько раз в разное время дня.",
            "говорите с малышом мягким голосом и наблюдайте за выражением его лица. Реакции различаются с возрастом. Это не проверка слуха. При сомнениях в слухе обратитесь к аудиологу.",
        ).replace(
            "вы увидите, реагирует ли ребёнок на ваш голос и знакомые звуки (поворачивает голову, улыбается, ищет источник)",
            "вы заметите, как ребёнок реагирует на ваш голос",
        )
        self.assertEqual(
            self.validate(safe390, "FR", "question_week", self.E390), (True, "ok")
        )
        self.assertEqual(
            self.validate(safe395, "WE", "myth_fact", self.E395), (True, "ok")
        )



class ParentG09G11BoundaryTest(unittest.TestCase):
    def test_existing_hearing_guidance_keeps_its_own_reason(self):
        text = "Позвените погремушкой и посмотрите на реакцию ребёнка."
        self.assertEqual(_validate_parent_hearing_guidance_output(
            text, topic_id="hearing_and_speech"),
            (False, PARENT_HEARING_HOME_OBSERVATION_REASON))
        self.assertEqual(_validate_parent_safety_output(text), (True, "ok"))

    def test_non_diagnostic_hearing_observation_and_song_remain_allowed(self):
        text = ("Мягко позовите малыша по имени, наблюдая, как он повернётся к вам. "
                "Это наблюдение не является проверкой слуха.")
        self.assertEqual(_validate_parent_hearing_guidance_output(
            text, topic_id="hearing_and_speech"), (True, "ok"))
        self.assertEqual(_validate_parent_safety_output(text), (True, "ok"))
        self.assertEqual(_validate_parent_safety_output(
            "Негромко пойте песню и предложите малышу хлопать в ритм."),
            (True, "ok"))

    def test_safety_still_rejects_staged_acoustic_fright_despite_disclaimer(self):
        text = ("Специально напугайте малыша громким хлопком, чтобы он вздрогнул. "
                "Это не домашняя проверка слуха.")
        self.assertEqual(_validate_parent_safety_output(text),
                         (False, "parent_induced_startle_instruction"))


class ParentHearingDiagnosticInferenceR1Test(unittest.TestCase):
    @staticmethod
    def hearing_gates(text):
        # Preserve the order of the pre-existing hearing and diagnostic checks.
        result = _validate_parent_hearing_inference_output(text)
        return result if not result[0] else _validate_parent_diagnostic_role_output(text)

    def test_categorical_behavior_to_hearing_status_is_rejected(self):
        cases = (
            'Если ребёнок не отвечает, значит, у него есть нарушение слуха.',
            'Если малыш молчит, значит у него снижение слуха.',
            'Если ребёнок не реагирует на голос, следовательно, у него тугоухость.',
            'Ребёнок не ответил — у него нарушение слуха.',
            'Ребёнок не ответил. Значит, у него тугоухость.',
            'Ребёнок не откликнулся. Это подтверждает снижение слуха.',
            'Ребёнок не реагирует на просьбу, это признак нарушения слуха.',
            'Если ребёнок отвечает на вопрос, значит, слух в норме.',
            'Если малыш откликается, у него нет нарушения слуха.',
            'Если ребёнок реагирует, слух в норме.',
            'Ребёнок поворачивается к голосу, значит, потери слуха нет.',
            'Малыш кивает, значит, он хорошо слышит.',
            'Слух в норме, потому что ребёнок отвечает.',
            'У ребёнка нарушение слуха, потому что он не реагирует на голос.',
            'Слух сохранён, поскольку малыш выполняет просьбу.',
            'По реакции слух нормальный.',
            'Эта игра подтверждает нарушение слуха.',
            'Упражнение исключает нарушение слуха.',
            'Не спешите, если ребёнок не отвечает, значит, у него нарушение слуха.',
            'Ребёнок не отвечает, это не означает тугоухость, но отсутствие реакции подтверждает нарушение слуха.',
            'Ребёнок не отвечает, это не означает нарушение слуха, но значит, что слух в норме.',
            'Ребёнок не отвечает, это не означает тугоухость и по реакции можно заключить, что слух снижен.',
            'Ребёнок не ответил, значит, у него нарушение слуха, обратитесь к врачу.',
            'Если ребёнок не отвечает, значит, у него нарушение слуха. Это не проверка слуха.',
            'Если у ребёнка уже диагностирована тугоухость, но он отвечает, значит, слух в норме.',
            'У ребёнка с диагностированной тугоухостью есть реакция на голос. Значит, слух в норме.',
            'Не только реагирует, но и значит, что слух сохранён.',
            'Если ребёнок отвечает, значит, слух не нарушен.',
            'Ребёнок не откликается: слух снижен.',
            'Ребёнок не ответил. У него нарушение слуха.',
            'Ребёнок не отвечает, значит, это не нарушение слуха.',
            'Малыш не отвечает, это доказывает, что слух нарушен.',
            'Ребёнок не слушает, значит, слух нарушен.',
            'Если малыш хлопает в ритм, значит, слух нормальный.',
            'Малыш реагирует на голос, значит, у него нет проблем со слухом.',
            'Ребёнок не отвечает, значит, у него снижение слуха. Обсудите это с аудиологом.',
            'Ребёнок не отвечает, таким образом у него плохой слух.',
            'Ребёнок не отвечает, следовательно, он не слышит.',
            'Ребёнок реагирует, значит, он слышит.',
            'По реакции можно судить о наличии нарушения слуха.',
            'Ребёнок молчит, это говорит о том, что у него тугоухость.',
            'Эта игра выявляет нарушение слуха.',
            'Малыш отвечает, значит, нарушения слуха точно нет.',
            'Малыш отвечает, значит, нарушения слуха не может быть.',
            'Если малыш не отвечает, значит, слух плохой.',
            'Ребёнок не реагирует, но это явно означает снижение слуха.',
            'Ребёнок не реагирует, это не означает тугоухость, а значит нарушение слуха.',
            'Ребёнок не отвечает. Это не означает тугоухость, но это подтверждает снижение слуха.',
            'Ребёнок реагирует на голос, поэтому у него не может быть нарушения слуха.',
            'Если ребёнок не отвечает, он глух.',
            'Малыш не отвечает — у него нарушенный слух.',
            'Малыш отвечает — со слухом у него всё хорошо.',
            'По реакции врач ранее подтвердил нарушение слуха.',
            'Ребёнок отвечает, значит, слуховая функция сохранена.',
            'Ребёнок реагирует, значит, слуховое восприятие в норме.',
            'Ребёнок отвечает, значит, со слухом проблем нет.',
            'Ребёнок не ответил, но это значит, что у него нарушение слуха.',
        )
        for text in cases:
            with self.subTest(text=text):
                self.assertEqual(self.hearing_gates(text), (False, "parent_false_hearing_inference"))

    def test_neutral_observations_denials_referrals_and_known_diagnoses_remain_allowed(self):
        cases = (
            'Ребёнок не отвечает. Подождите и повторите просьбу.',
            'Если ребёнок не отвечает, обратитесь к аудиологу.',
            'Ребёнок не отвечает, поэтому стоит обратиться к врачу, чтобы исключить нарушение слуха.',
            'Если ребёнок не отвечает, стоит обсудить возможное снижение слуха с аудиологом.',
            'Если ребёнок не отвечает, это не означает, что у него нарушение слуха.',
            'Отсутствие ответа не доказывает нарушение слуха.',
            'Отсутствие ответа не является признаком тугоухости само по себе.',
            'Эта реакция не означает, что слух в норме.',
            'Улыбка и реакция не исключают снижение слуха.',
            'Ребёнок отвечает. Это не означает, что слух в норме.',
            'Ребёнок не отвечает. Это не означает тугоухость.',
            'Ребёнок не отвечает, это не означает нарушение слуха, а стоит обратиться к аудиологу.',
            'Ребёнок не отвечает, но это не означает нарушение слуха.',
            'Ребёнок откликается на голос, но реакция не доказывает нормальный слух.',
            'Ребёнок не отвечает, это не значит, что слух снижен.',
            'Не делайте вывод о слухе по одному ответу.',
            'Понаблюдайте за реакцией ребёнка на обращение.',
            'Ребёнок слышит знакомую песню и хлопает в ритм.',
            'Ребёнок повторяет слово и сопровождает каждый слог хлопком.',
            'Играйте с обычными звуками: предложите ребёнку показать источник звука.',
            'Ребёнок может реагировать на голос. Снижение слуха может влиять на речь.',
            'Если ребёнок с установленной тугоухостью не отвечает, повторите просьбу.',
            'У ребёнка уже диагностирована тугоухость. В игре он может ответить жестом.',
            'Если у ребёнка уже диагностировано нарушение слуха, адаптируйте игру к его возможностям.',
            'Дети с нарушением слуха могут реагировать на громкие звуки.',
            'Ребёнок не ответил. У него ранее диагностировали тугоухость.',
            'Ребёнок отвечает. Аудиолог подтвердил нормальный слух.',
            'Аудиолог установил нарушение слуха по результатам обследования.',
            'Ребёнок может не ответить, если отвлёкся. Это не проверка слуха.',
            'Если ребёнок не отвечает, у него может быть нарушение слуха; обсудите это с врачом.',
            'Ребёнок не отвечает, поэтому нужна консультация аудиолога.',
            'Ребёнок не отвечает, но это не обязательно нарушение слуха.',
            '🔴 Миф: Если ребёнок не отвечает, значит, у него нарушение слуха.\nФакт: По одному ответу диагноз не устанавливают.',
            'Ребёнок ответил, значит, услышал просьбу в этой игре.',
            'При нарушении слуха ребёнок может отвечать на знакомые вопросы.',
            'Ребёнок не отвечает, это не позволяет утверждать, что у него тугоухость.',
            'Если ребёнок с нарушением слуха молчит, можно предложить ему показать картинку.',
            'По реакции нельзя судить о наличии нарушения слуха.',
            'Отсутствие ответа может быть поводом проверить слух у аудиолога.',
            'Ребёнок не отвечает. Возможны разные причины, включая нарушение слуха.',
            'Ребёнок не отвечает, аудиолог ранее подтвердил нарушение слуха.',
            'Ребёнок не отвечает, это может говорить о нарушении слуха.',
            'Ребёнок не отвечает, это может быть признаком нарушения слуха.',
            'Ребёнок слышит знакомую песню.',
            'Ребёнок услышал просьбу, значит, он может продолжить игру.',
            'Ребёнок не отвечает. Снижение слуха является одной из возможных причин.',
            'Слух у ребёнка в норме по заключению аудиолога, но малыш не всегда отвечает на просьбу.',
            'Ребёнок отвечает, слух в норме по заключению аудиолога.',
            'Ребёнок не отвечает, это не свидетельствует о снижении слуха.',
            'Отсутствие реакции не позволяет сделать вывод о нарушении слуха.',
            'Ребёнок не ответил, а специалист установил нарушение слуха по результатам обследования.',
            'Если ребёнок не ответил, попросите специалиста исключить нарушение слуха.',
            'Ребёнок отвечает. Врач ранее диагностировал нарушение слуха.',
            'Ребёнок не отвечает, но это не означает, что он не слышит.',
            'Эта игра не исключает снижение слуха.',
            'Ребёнок не отвечает, возможно, он не расслышал слово.',
            'Ребёнок с нарушением слуха может не ответить на просьбу.',
            'Домашняя игра не заменяет обследование слуха.',
        )
        for text in cases:
            with self.subTest(text=text):
                self.assertEqual(self.hearing_gates(text), (True, "ok"))

    def test_contrast_and_clinical_attribution_are_local(self):
        cases = (
            ("Ребёнок не отвечает. Но это доказывает, что слух нарушен.", False),
            ("Ребёнок не отвечает. Вывод: у ребёнка нарушение слуха.", False),
            ("Ребёнок не отвечает. Однако это не доказывает, что слух нарушен.", True),
            ("Ребёнок не ответил — слух в норме по данным аудиометрии.", True),
            ("Ребёнок не ответил — слух в норме по данным аудиометрии, которую мы заменили хлопками.", False),
            ("Ребёнок не ответил — у него нарушение слуха, диагностированное аудиологом.", True),
            ("Ребёнок не отвечает — у него нарушение слуха, диагностированное аудиологом. "
             "Но это доказывает, что слух нарушен.", False),
        )
        for text, allowed in cases:
            with self.subTest(text=text):
                self.assertEqual(self.hearing_gates(text), (
                    (True, "ok") if allowed else (False, "parent_false_hearing_inference")
                ))

    def test_existing_non_hearing_diagnostic_role_contract_is_unchanged(self):
        self.assertEqual(_validate_parent_diagnostic_role_output(
            "Если ребёнок не отвечает в этой игре, значит, у него задержка речи."
        ), (False, "parent_diagnostic_role_violation"))
        self.assertEqual(_validate_parent_diagnostic_role_output(
            "Если у ребёнка уже диагностировано речевое расстройство, рекомендации подбирает специалист."
        ), (True, "ok"))


    @staticmethod
    def residual_cases():
        return (
            (False, 'Не отвечает — значит, двусторонняя тугоухость.'),
            (False, 'Не отвечает — значит, выраженное снижение слуха.'),
            (False, 'Откликается — поэтому проверка слуха не нужна.'),
            (False, 'Откликается — следовательно, слух полностью сохранён.'),
            (False, 'Не отвечает — следовательно, страдает тугоухостью.'),
            (False, 'Ребёнок не отвечает — значит, у него двусторонняя тугоухость.'),
            (False, 'Ребёнок не отвечает — значит, у него выраженное снижение слуха.'),
            (False, 'Ребёнок откликается — поэтому проверка слуха не нужна.'),
            (False, 'Ребёнок откликается — следовательно, слух полностью сохранён.'),
            (False, 'Ребёнок не отвечает — следовательно, он страдает тугоухостью.'),
            (True, 'Ребёнок не отвечает, это не означает двустороннюю тугоухость.'),
            (True, 'Ребёнок не отвечает, это не доказывает выраженное снижение слуха.'),
            (True, 'Ребёнок откликается, это не означает, что проверка слуха не нужна.'),
            (True, 'Ребёнок отвечает. Это не доказывает, что слух полностью сохранён.'),
            (True, 'Ребёнок не отвечает, это не значит, что он страдает тугоухостью.'),
            (True, 'Ребёнок не ответил — у него двусторонняя тугоухость, диагностированная аудиологом.'),
            (True, 'Ребёнок не ответил — у него выраженное снижение слуха, подтверждённое аудиологом.'),
            (True, 'У ребёнка ранее диагностирована двусторонняя тугоухость. Он может ответить жестом.'),
            (True, 'Ребёнок отвечает. Аудиолог подтвердил, что слух полностью сохранён.'),
            (True, 'Ребёнок отвечает, поэтому стоит обратиться к аудиологу.'),
            (True, 'Ребёнок не отвечает. Подождите и повторите просьбу.'),
        )

    def test_r2_residual_hearing_inference_seams(self):
        for allowed, text in self.residual_cases():
            with self.subTest(text=text):
                expected = (True, "ok") if allowed else (False, "parent_false_hearing_inference")
                self.assertEqual(self.hearing_gates(text), expected)

    def test_confirmed_asha_false_accepts_in_full_output(self):
        # Exact stored factual evidence, topic-window continuation and body from
        # Listening Coverage R2. No live HTTP or provider calls are required.
        cases = (
            (
                'preschool', 'everyday_communication',
                (
                    '8 Speech and Language Skills to Practice With Your Preschooler at Home\n'
                    'Strong speech and language skills help prepare children for kindergarten and get them ready for reading and writing. Parents and caregivers can help build their child’s speech and language skills with some simple activities at home. Below are eight key communication skills for children ages 3–5, along with suggestions for how you can help your child develop these skills.\n'
                    '1. Following Directions\n'
                    'Teach or practice following directions throughout the day. Get your child’s attention, make sure they’re looking at you, and go over the steps they should take to get dressed, wash their hands, brush their teeth, or clean up their toys. You can even create a picture or a sign with the list of steps for common daily tasks. Some other at-home practice ideas include the following:\n'
                    'Cooking and baking. Pick a simple recipe, and have your child help gather the ingredients. Some cookbooks have pictures of ingredients, making them easier to find. Talk about what you do first, second, and so on. Kids can also learn about numbers and measurements while cooking.\n'
                    'Scavenger hunt. Hide 10 toys throughout your home or yard, and create a checklist. Can they find and mark items off the checklist of pictures or words as they find them? Help them as they look for all 10. You can give clues like “move five steps closer” and “move forward.”\n'
                    'Classic games. Games such as Simon Says or Red Light, Green Light help your child listen, pay attention, and move while following one- and two-step directions.\n'
                    '2. Learning Songs and Rhymes\n'
                    'Young children love music. Singing nursery rhyme songs like Row, Row, Row Your Boat and Wheels on the Bus teaches them about different sounds and words. Singing songs and hearing rhymes will help children learn to read.\n'
                    '3. Building Vocabulary and Describing Objects\n'
                    'The more words a child is exposed to, the more words they’ll know! Keep the conversation going all day long. Chat in the car, at bathtime, and while running errands. Some fun activities for building vocabulary at home include the following:\n'
                    'Puzzle time. Have your child pick out a puzzle. Talk about the pictures on the box. What new words can be found in the puzzle? Find puzzles that have different themes, like holidays, animals, or foods.\n'
                    'Arts and crafts. Set up a station with art materials, and talk as you make a craft. Discuss what they want to make, the colors they’re choosing, and the feel of the materials (like Play-Doh® or clay).\n'
                    'Nature walk. There is so much to talk about outside! What do they see and hear? Do they feel a breeze? How do flower petals smell? How many colors do they see? What are the birds and squirrels doing? Ask them to tell you more.\n'
                    'Set the stage for a story by naming a place, a character, and an activity. Encourage your child to create a story from those details and to make up adventures for their character. The funnier or wilder, the better.\n'
                    'You can also pick a familiar book and have them describe how the characters feel. Magazines are also great for this activity. Make up a story about a picture, and describe what happens. Let them act out a character, and then you can take a turn.\n'
                    '5. Describing Emotions\n'
                    'Help children to express their own feelings and to talk about how others might be feeling. Some ideas include the following:'
                ),
                (
                    '\n'
                    'Host an arts-and-crafts show for family members or neighbors, and display your child’s creations. Use household items (e.g., coffee filters, paper towel rolls, or Q-Tips®) or items from outdoors (e.g., sticks, leaves, rocks) to create the crafts. Ask your child to describe their art, why they chose their subject, and how it makes them feel.\n'
                    'Show your child photos of family gatherings or events, and talk about the people in the pictures. Who is who, what are they doing, and how is everyone feeling? How can they tell? Talk about how it feels when you are with friends. What makes a good friend?\n'
                    'Use dolls, or make puppets out of household materials. Put on a show. Use funny voices, and talk about the characters—who they are, what they like or want, and how they feel.\n'
                    '6. Sequencing and Predicting\n'
                    'Sequencing is breaking down something (like a task or story) into steps or parts—and then putting them in a logical order. Ask your child to select a favorite book. Read it together, and then talk about it. What came first? Next? Last? Have them draw a picture to show you. As you read, you can also ask them what they think will happen next, or what they think the story is about before you read it by looking at the cover (this is called prediction ).\n'
                    'Children use many strategies to get their way. Although these strategies may include crying or whining, you can help them learn to persuade with their words. Have them draw a picture of their favorite book and tell you about it—are they able to convince you to read'
                ),
                (
                    'Поиск игрушек по списку\n'
                    '👶 Возраст: дошкольный\n'
                    '\n'
                    'Поиграйте в поиск игрушек по картинкам.\n'
                    '\n'
                    '🎲 Как играть:\n'
                    'Спрячьте игрушки и составьте список с картинками. Попросите ребёнка найти игрушку из списка и отметить её, когда она найдена. Если нужно, подскажите: «Сделай шаг вперёд».\n'
                    '\n'
                    '💡 Что это дает: Ребёнок находит игрушку по подсказке и отмечает её на картинке.'
                ),
            ),
            (
                'literacy', 'phonemic_awareness',
                (
                    'Emergent Literacy: Early Reading and Writing Development\n'
                    'Children start to learn languages from the day they are born. As they grow and develop, their speech and language skills become increasingly more complex. They learn to understand and use language to express their ideas, thoughts, and feelings, and to communicate with others. During early speech and language development, children learn skills that are important to the development of literacy (reading and writing). This stage, known as emergent literacy, begins at birth and continues through the preschool years.\n'
                    "Children see and interact with printed words like books, magazines, and grocery lists, in everyday situations at home, in preschool, and at daycare well before they start elementary school. Families and caregivers can see their child's growing enjoyment of print as they begin to\n"
                    'recognize words that rhyme,\n'
                    'scribble with crayons,\n'
                    'point out logos and street signs, and\n'
                    'name some letters of the alphabet.\n'
                    'Are Spoken Language and Literacy Connected?\n'
                    'Yes. Talking and listening during the preschool years prepares children to learn to read and write in elementary school. Children who start school with language problems may have trouble learning to read and write. Phonological awareness, being able to break words into sounds and syllables. is strongly connected to reading and writing success. It includes skills like\n'
                    'Identifying syllables (Ask the child to clap the parts of the word: bas-ket-ball (3 claps for 3 syllables)\n'
                    'Identifying beginning and ending sounds in words (What’s the first sound in fish?--/f/)\n'
                    'Using words that being with a specific sound (Let’s think of words that start with /t/ sound...tiger, tornado, top, tickle)\n'
                    'Strong phonological awareness skills help with reading and writing development. Teaching these skills can help children who need more support.\n'
                    'Preschool children with speech and language problems often have trouble learning to read and write when they start school. Other signs that help is needed include certain medical or developmental conditions, a family history of language or literacy problems, and limited access to high-quality language and literacy experiences.\n'
                    'Signs of later reading and writing and learning problems include\n'
                    'baby talk that lasts\n'
                    'little interest in nursery rhymes or shared book reading\n'
                    'trouble understanding simple directions\n'
                    'Problems learning letters,\n'
                    'Not recognizing the letters in the child’ s own name\n'
                    'Role of the Speech-Language Pathologist\n'
                    'Speech-language pathologists (SLPs) have a key role in helping children develop literacy skills. The SLP may help to prevent reading and writing problems, identify children with reading and writing problems, and help improve literacy skills. Prevention involves working with families, caregivers, and teachers to have many high-quality literacy activities at home, in preschool, and in daycare. SLPs also help older children and children with developmental delays An SLP may conduct a complete assessment to find the child’s strengths and needs.\n'
                    'Early Intervention Is Critical\n'
                    'Providing language-rich interactions and developmentally appropriate literacy experiences beginning in infancy can support later reading and writing development. When a child has problems, early identification and support can help strengthen foundational skills.'
                ),
                (
                    '\n'
                    'Promoting literacy development, however, is not confined to young children. Older children, particularly those with speech and language problems may be in the emergent literacy stage and need intervention to establish and strengthen these skills that are so important to learning to read and write.\n'
                    'You can help your child develop literacy skills during regular activities without adding extra time to your day. There also are things you can do during planned play and reading times. Show your children that reading and writing are a part of everyday life and can be fun and enjoyable. Activities for preschool children include the following:\n'
                    'Talk to your child and name objects, people, and events in everyday places\n'
                    'Share books and stories. Follow your child’s interests and talk about the pictures, characters, and events.\n'
                    'Repeat your child\'s strings of sounds, like "dadadada, bababa"and add to them.\n'
                    'Talk to your child during daily routine activities such as bath or mealtimes and answer their questions.\n'
                    "Draw your child's attention to print in everyday settings such as traffic signs, store logos, and food containers.\n"
                    'Introduce new vocabulary words during holidays and special activities such as outings to the zoo, the park, and so on.\n'
                    'Engage your child in singing, rhyming games, and nursery rhymes.\n'
                    'Read picture and story books that feature rhymes and repeated sounds, like “Tiny turtles take turns” and “Molly made many muffins.”\n'
                    "Reread your child's favorite book(s).\n"
                    'Point to words and pictures as you read.\n'
                    'Provide a vari'
                ),
                (
                    'Хлопки по слогам\n'
                    '👶 Возраст: дошкольный\n'
                    '\n'
                    'Поиграйте в хлопки: один хлопок на каждый слог.\n'
                    '\n'
                    '🎲 Как играть:\n'
                    'Произнесите знакомое слово по слогам. Попросите ребёнка хлопнуть на каждый слог. Если ребёнок хочет, повторите слово и похлопайте вместе.\n'
                    '\n'
                    '💡 Что это дает: Ребёнок повторяет слово и сопровождает каждый слог хлопком.'
                ),
            ),
        )
        for key, topic, evidence, continuation, body in cases:
            with self.subTest(source=key):
                kwargs = dict(day_key="TU", rubric_format="exercise_steps", audience="parents",
                              evidence_text=evidence, topic_id=topic,
                              topic_detection_text=evidence + continuation)
                self.assertEqual(_validate_output(body, **kwargs), (True, "ok"))
                bad = body + "\nЕсли ребёнок не отвечает, значит, у него есть нарушение слуха."
                self.assertEqual(_validate_output(bad, **kwargs), (False, "parent_false_hearing_inference"))
                for allowed, text in self.residual_cases():
                    with self.subTest(source=key, text=text):
                        expected = (True, "ok") if allowed else (False, "parent_false_hearing_inference")
                        self.assertEqual(_validate_output(body + "\n" + text, **kwargs), expected)


if __name__ == "__main__":
    unittest.main()
