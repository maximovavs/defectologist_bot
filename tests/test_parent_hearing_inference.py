import unittest

from src.services.llm_generator import (
    PARENT_EDITORIAL_PROMPT_RULE,
    PARENT_HEARING_HOME_OBSERVATION_REASON,
    PARENT_HEARING_SPECIALIST_ROUTING_REASON,
    _parent_content_repair_instruction,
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


if __name__ == "__main__":
    unittest.main()
