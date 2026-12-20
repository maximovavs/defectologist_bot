import inspect
import random
from pathlib import Path
import unittest
from unittest.mock import patch

import yaml

from src.publisher import run_publisher as publisher
from src.publisher.run_publisher import order_candidates_for_rubric
from src.services.topic_policy import (
    RUBRIC_TOPIC_ROTATION,
    TOPIC_DEFINITIONS,
    TOPIC_HASHTAGS,
    TOPICS,
    detect_evidence_topics,
    rank_candidates_for_topic,
    select_topic_plan,
)


ROOT = Path(__file__).resolve().parents[1]

EXPECTED_MYTH_FACT_ROTATION = (
    "bilingualism",
    "speech_sounds",
    "hearing_and_speech",
    "early_communication",
    "preliteracy",
)

EXPECTED_NON_MYTH_ROTATIONS = {
    "tip_of_day": (
        "early_communication", "vocabulary_phrase", "everyday_communication", "hearing_and_speech",
        "speech_sounds", "bilingualism",
    ),
    "play_and_speak": (
        "vocabulary_phrase", "phonemic_awareness", "grammar", "narrative_speech", "preliteracy",
        "everyday_communication",
    ),
    "bilingual_corner": (
        "bilingualism", "hearing_and_speech", "speech_sounds", "early_communication",
        "vocabulary_phrase", "preliteracy",
    ),
    "question_week": (
        "early_communication", "vocabulary_phrase", "speech_sounds", "phonemic_awareness", "grammar",
        "narrative_speech", "preliteracy", "hearing_and_speech", "bilingualism", "everyday_communication",
    ),
    "method_piggybank": (
        "speech_sounds", "phonemic_awareness", "vocabulary_phrase", "grammar", "narrative_speech",
        "preliteracy",
    ),
    "age_norms": (
        "early_communication", "vocabulary_phrase", "speech_sounds", "hearing_and_speech",
    ),
}


class TopicPolicyTest(unittest.TestCase):
    def test_all_topics_have_complete_definitions(self):
        self.assertEqual(set(TOPICS), set(TOPIC_DEFINITIONS))
        self.assertEqual(set(TOPICS), set(TOPIC_HASHTAGS))
        for topic_id, definition in TOPIC_DEFINITIONS.items():
            with self.subTest(topic_id=topic_id):
                self.assertTrue(definition.title)
                self.assertTrue(definition.hashtag.startswith("#"))
                self.assertGreaterEqual(len(definition.keywords), 3)

    def test_rotations_contain_only_known_topics(self):
        for rubric_id, rotation in RUBRIC_TOPIC_ROTATION.items():
            with self.subTest(rubric_id=rubric_id):
                self.assertTrue(rotation)
                self.assertTrue(set(rotation).issubset(TOPICS))
                self.assertEqual(len(rotation), len(set(rotation)))

    def test_selection_is_deterministic_rotation_bounded_unique_and_covers_rotation(self):
        rubrics = tuple(RUBRIC_TOPIC_ROTATION)
        selected_by_rubric = {rubric_id: [] for rubric_id in rubrics}

        for week in range(1, 54):
            week_key = f"2026-W{week:02d}"
            forward = {
                rubric_id: select_topic_plan(rubric_id, week_key).preferred_topic_id
                for rubric_id in rubrics
            }
            reverse = {
                rubric_id: select_topic_plan(rubric_id, week_key).preferred_topic_id
                for rubric_id in reversed(rubrics)
            }
            with self.subTest(week=week):
                self.assertEqual(forward, reverse)
                self.assertEqual(len(set(forward.values())), len(rubrics), forward)
                for rubric_id, topic_id in forward.items():
                    self.assertIn(topic_id, RUBRIC_TOPIC_ROTATION[rubric_id])
                    selected_by_rubric[rubric_id].append(topic_id)

        for rubric_id, rotation in RUBRIC_TOPIC_ROTATION.items():
            with self.subTest(rubric_id=rubric_id):
                self.assertEqual(set(selected_by_rubric[rubric_id]), set(rotation))

        self.assertGreater(
            selected_by_rubric["question_week"].count("preliteracy"),
            0,
            "question_week/preliteracy must not be starved by weekly coordination",
        )

    def test_coordination_falls_back_softly_when_unique_plan_is_impossible(self):
        one_topic_rotations = {
            rubric_id: ("early_communication",)
            for rubric_id in RUBRIC_TOPIC_ROTATION
        }
        with patch.dict(RUBRIC_TOPIC_ROTATION, one_topic_rotations, clear=False):
            selected = {
                rubric_id: select_topic_plan(rubric_id, "2026-W38").preferred_topic_id
                for rubric_id in RUBRIC_TOPIC_ROTATION
            }
        self.assertEqual(set(selected.values()), {"early_communication"})

    def test_override_and_invalid_override(self):
        plan = select_topic_plan("bilingual_corner", "2026-W29", "speech_sounds")
        self.assertEqual(plan.preferred_topic_id, "speech_sounds")
        self.assertTrue(plan.override_used)
        with self.assertRaisesRegex(ValueError, "not allowed"):
            select_topic_plan("age_norms", "2026-W29", "bilingualism")
        self.assertEqual(select_topic_plan("unknown", "2026-W29").preferred_topic_id, "")
        self.assertNotIn("hash(", inspect.getsource(__import__("src.services.topic_policy", fromlist=["x"])))

    def test_topics_config_uses_registered_source_ids(self):
        topics_cfg = yaml.safe_load((ROOT / "config" / "topics.yml").read_text(encoding="utf-8"))
        source_cfg = yaml.safe_load((ROOT / "config" / "sources.yml").read_text(encoding="utf-8"))
        registered = {item.get("id") for item in source_cfg.get("sources", [])}
        configured = {
            source_id
            for topic in (topics_cfg.get("topics", {}) or {}).values()
            for source_id in (topic.get("source_ids", []) or [])
        }
        self.assertTrue(configured)
        self.assertTrue(configured.issubset(registered))

    def test_targeted_source_expansion_keeps_rubric_and_topic_scope(self):
        source_id = "raisingchildren_toddler_talking"
        nlg_id = "nlg_developing_spoken_language_activities"
        sources = publisher.load_sources()
        mapping = publisher.load_topic_source_ids()
        rubrics = yaml.safe_load((ROOT / "config" / "rubrics.yml").read_text())["audiences"]
        url = (
            "https://raisingchildren.net.au/toddlers/connecting-communicating/"
            "communicating/toddlers-talking"
        )
        self.assertEqual(
            [sid for sid, source in sources.items() if url in (source.urls or [source.url])],
            [source_id],
        )
        self.assertEqual(sources[source_id].type, "static")
        for sid, expected_rubric, expected_topic in (
            (source_id, "play_and_speak", "everyday_communication"),
            (nlg_id, "method_piggybank", "grammar"),
        ):
            with self.subTest(source_id=sid):
                self.assertEqual(
                    [r["id"] for aud in rubrics.values() for r in aud["rubrics"]
                     if sid in r.get("sources", [])],
                    [expected_rubric],
                )
                self.assertEqual(
                    [topic for topic, ids in mapping.items() if sid in ids],
                    [expected_topic],
                )

    def test_method_piggybank_confirmed_sources_receive_topic_priority(self):
        topic_sources = publisher.load_topic_source_ids()
        fallback = {
            "source_id": "asha_school_readiness_language_activities",
            "title": "",
            "summary": "",
            "link": "https://www.asha.org/news/2023/how-to-build-back-to-school-readiness/",
        }
        cases = (
            ("phonemic_awareness", "asha_communication_milestones_3_to_4", "3-to-4"),
            ("grammar", "asha_communication_milestones_4_to_5", "4-to-5"),
        )
        for topic_id, source_id, age_slug in cases:
            with self.subTest(topic_id=topic_id):
                candidate = {
                    "source_id": source_id,
                    "title": "",
                    "summary": "",
                    "link": (
                        "https://www.asha.org/public/developmental-milestones/"
                        f"communication-milestones-{age_slug}-years/"
                    ),
                }
                candidates = [fallback, candidate]
                self.assertEqual(
                    rank_candidates_for_topic(candidates, topic_id, set()),
                    candidates,
                )
                self.assertEqual(
                    rank_candidates_for_topic(candidates, topic_id, topic_sources[topic_id]),
                    [candidate, fallback],
                )

    def test_method_piggybank_topic_priority_does_not_replace_evidence_routing(self):
        topic_sources = publisher.load_topic_source_ids()
        cases = (
            ("phonemic_awareness", "asha_communication_milestones_3_to_4", "Use rhyming words."),
            ("grammar", "asha_communication_milestones_4_to_5", "Uses at least one irregular plural form."),
        )
        for topic_id, source_id, evidence in cases:
            with self.subTest(topic_id=topic_id):
                self.assertEqual(
                    publisher._resolve_effective_topic_id(
                        "method_piggybank", source_id, topic_id, evidence, topic_sources,
                    ),
                    (topic_id, ""),
                )
                for probe, expected in (
                    ("Play together and take a break.", ""),
                    ("Practice expressive vocabulary.", "vocabulary_phrase"),
                ):
                    self.assertEqual(
                        publisher._resolve_effective_topic_id(
                            "method_piggybank", source_id, topic_id, probe, topic_sources,
                        ),
                        (expected, ""),
                    )

    def test_ranking_prefers_source_and_keyword_without_dropping_candidates(self):
        candidates = [
            {"source_id": "other", "title": "Общая статья", "link": "https://example.org/general"},
            {"source_id": "topic_source", "title": "Материалы про фонематический слух", "link": "https://example.org/topic"},
            {"source_id": "other", "title": "Фонематический слух дома", "link": "https://example.org/keyword"},
        ]
        ranked = rank_candidates_for_topic(candidates, "phonemic_awareness", {"topic_source"})
        self.assertEqual(len(ranked), len(candidates))
        self.assertEqual(ranked[0]["source_id"], "topic_source")

    def test_ranking_preserves_ties_and_existing_round_robin(self):
        candidates = [
            {"source_id": "a", "title": "Один", "link": "https://a.example/1"},
            {"source_id": "b", "title": "Два", "link": "https://b.example/1"},
            {"source_id": "a", "title": "Три", "link": "https://a.example/2"},
        ]
        ranked = rank_candidates_for_topic(candidates, "grammar", set())
        self.assertEqual(ranked, candidates)
        rr = order_candidates_for_rubric("method_piggybank", candidates, random.Random(7))
        self.assertEqual(
            rank_candidates_for_topic(rr, "grammar", set()),
            rr,
        )

    def test_topic_ranking_keeps_large_source_from_filling_scan_window(self):
        candidates = [
            {"source_id": "large", "title": "", "link": f"https://large.example/{index}"}
            for index in range(25)
        ] + [
            {"source_id": "small_a", "title": "", "link": "https://a.example/1"},
            {"source_id": "small_b", "title": "", "link": "https://b.example/1"},
        ]
        ranked = rank_candidates_for_topic(candidates, "grammar", {"large"})
        self.assertGreater(len({item["source_id"] for item in ranked[:25]}), 1)

    def test_detector_matches_all_explicit_topics(self):
        examples = {
            "early_communication": "Ранняя коммуникация и совместное внимание в игре.",
            "vocabulary_phrase": "Расширение словаря и фразовая речь из двух слов.",
            "speech_sounds": "Артикуляция и звукопроизношение согласных.",
            "phonemic_awareness": "Фонематический слух и различение звуков.",
            "grammar": "Грамматический строй, окончания и множественное число.",
            "narrative_speech": "Связная речь, рассказ и пересказ истории.",
            "preliteracy": "Подготовка к чтению и письму, print awareness.",
            "hearing_and_speech": "Слуховое восприятие и hearing screening.",
            "bilingualism": "Двуязычие и поддержка домашнего языка.",
            "everyday_communication": "Повседневное общение в ежедневных ситуациях.",
        }
        for topic_id, evidence in examples.items():
            with self.subTest(topic_id=topic_id):
                self.assertIn(topic_id, detect_evidence_topics(evidence))

    def test_detector_leaves_generic_text_unclassified(self):
        self.assertEqual(
            detect_evidence_topics("Статья содержит общую информацию для специалистов и родителей."),
            (),
        )

    def test_speech_and_language_phrase_alone_is_not_hearing(self):
        topics = detect_evidence_topics(
            "Speech and language development can be supported through conversation and shared reading."
        )
        self.assertNotIn("hearing_and_speech", topics)

    def test_hearing_specific_cues_still_detect_hearing(self):
        examples = (
            "A hearing screening can identify children who need further assessment.",
            "Hearing loss may affect access to spoken language.",
            "Понаблюдайте за реакцией на звук, а проверку слуха проводит специалист.",
        )
        for evidence in examples:
            with self.subTest(evidence=evidence):
                self.assertIn("hearing_and_speech", detect_evidence_topics(evidence))

    def test_myth_fact_rotation_is_five_covered_topics(self):
        self.assertEqual(RUBRIC_TOPIC_ROTATION["myth_fact"], EXPECTED_MYTH_FACT_ROTATION)
        self.assertNotIn("everyday_communication", RUBRIC_TOPIC_ROTATION["myth_fact"])
        self.assertIn("everyday_communication", TOPICS)
        self.assertGreater(
            len(RUBRIC_TOPIC_ROTATION["myth_fact"]) * 7,
            publisher.SOURCE_COOLDOWN_DAYS,
        )

    def test_other_rotations_are_unchanged_by_p2f(self):
        actual = {
            rubric_id: rotation
            for rubric_id, rotation in RUBRIC_TOPIC_ROTATION.items()
            if rubric_id != "myth_fact"
        }
        self.assertEqual(actual, EXPECTED_NON_MYTH_ROTATIONS)

    def test_age_norms_rotation_excludes_everyday_communication(self):
        self.assertNotIn("everyday_communication", RUBRIC_TOPIC_ROTATION["age_norms"])
        self.assertIn("hearing_and_speech", RUBRIC_TOPIC_ROTATION["age_norms"])

    def test_age_norms_has_tier1_milestone_capacity(self):
        source_cfg = yaml.safe_load((ROOT / "config" / "sources.yml").read_text(encoding="utf-8"))
        rubrics_cfg = yaml.safe_load((ROOT / "config" / "rubrics.yml").read_text(encoding="utf-8"))
        sources_by_id = {item.get("id"): item for item in source_cfg.get("sources", [])}
        age_norms = next(
            item
            for item in rubrics_cfg["audiences"]["parents"]["rubrics"]
            if item.get("id") == "age_norms"
        )
        age_source_ids = set(age_norms["sources"])
        self.assertIn("cdc_developmental_milestones", age_source_ids)
        self.assertIn("asha_developmental_milestones", age_source_ids)

        expected_cdc = {
            "https://www.cdc.gov/act-early/milestones/18-months.html",
            "https://www.cdc.gov/act-early/milestones/30-months.html",
            "https://www.cdc.gov/act-early/milestones/3-years.html",
            "https://www.cdc.gov/act-early/milestones/4-years.html",
            "https://www.cdc.gov/act-early/milestones/5-years.html",
        }
        expected_asha = {
            "https://www.asha.org/public/developmental-milestones/communication-milestones-birth-to-1-year/",
            "https://www.asha.org/public/developmental-milestones/communication-milestones-13-to-18-months/",
            "https://www.asha.org/public/developmental-milestones/communication-milestones-19-to-24-months/",
            "https://www.asha.org/public/developmental-milestones/communication-milestones-2-to-3-years/",
            "https://www.asha.org/public/developmental-milestones/communication-milestones-3-to-4-years/",
            "https://www.asha.org/public/developmental-milestones/communication-milestones-4-to-5-years/",
        }
        cdc_urls = set(sources_by_id["cdc_developmental_milestones"]["urls"])
        asha_urls = set(sources_by_id["asha_developmental_milestones"]["urls"])
        self.assertTrue(expected_cdc.issubset(cdc_urls))
        self.assertTrue(expected_asha.issubset(asha_urls))

        scientific_domains = source_cfg["quality"]["scientific_domains"]
        added_urls = expected_cdc | expected_asha
        for url in added_urls:
            domain = publisher.safe_domain(url).removeprefix("www.")
            with self.subTest(url=url):
                self.assertIn(domain, {"cdc.gov", "asha.org"})
                self.assertTrue(publisher.is_scientific_domain(domain, scientific_domains))

        static_pool = [
            url
            for source_id in age_source_ids
            for url in sources_by_id[source_id].get("urls", [])
            if sources_by_id[source_id].get("type") == "static"
        ]
        self.assertGreaterEqual(len(static_pool), 28)
        tier1_static_pool = {
            url
            for url in static_pool
            if publisher.is_scientific_domain(publisher.safe_domain(url), scientific_domains)
        }
        self.assertGreaterEqual(len(tier1_static_pool), 24)
        self.assertTrue(
            publisher._requires_tier1_source(
                "age_norms",
                "early_communication",
                "Communication milestones by age: at 24 months children may combine words.",
            )
        )

    @staticmethod
    def _rubric_source_ids():
        rubrics_cfg = yaml.safe_load((ROOT / "config" / "rubrics.yml").read_text(encoding="utf-8"))
        by_rubric = {}
        for audience in rubrics_cfg["audiences"].values():
            for item in audience.get("rubrics", []) or []:
                by_rubric.setdefault(item["id"], set()).update(item.get("sources", []) or [])
        return by_rubric

    def test_age_norms_has_exclusive_tier1_reserve_beyond_cooldown(self):
        # 2026-12-20 (W51) posted nothing: every age_norms post since 2026-11-01 came
        # from CDC milestone pages, and on that Sunday each one was in the 28-day URL
        # cooldown (own posts and play_and_speak's 4-years post) or a source-semantic
        # duplicate. A reserve that only age_norms can consume must outlast the cooldown.
        source_cfg = yaml.safe_load((ROOT / "config" / "sources.yml").read_text(encoding="utf-8"))
        sources_by_id = {item.get("id"): item for item in source_cfg.get("sources", [])}
        by_rubric = self._rubric_source_ids()
        reserve = sources_by_id["cdc_infant_toddler_milestones"]
        self.assertEqual(reserve["type"], "static")
        self.assertEqual(
            [rubric for rubric, ids in by_rubric.items() if "cdc_infant_toddler_milestones" in ids],
            ["age_norms"],
        )
        other_urls = {
            url
            for source_id, item in sources_by_id.items()
            if source_id != "cdc_infant_toddler_milestones"
            for url in (item.get("urls") or [])
        }
        scientific_domains = source_cfg["quality"]["scientific_domains"]
        for url in reserve["urls"]:
            with self.subTest(url=url):
                self.assertTrue(url.startswith("https://www.cdc.gov/act-early/milestones/"))
                self.assertNotIn(url, other_urls)
                self.assertTrue(
                    publisher.is_scientific_domain(publisher.safe_domain(url), scientific_domains)
                )
        weekly_slots_in_cooldown = publisher.SOURCE_COOLDOWN_DAYS // 7
        self.assertGreater(len(set(reserve["urls"])), weekly_slots_in_cooldown)

    def test_age_norms_pool_is_scanned_in_one_production_run(self):
        source_cfg = yaml.safe_load((ROOT / "config" / "sources.yml").read_text(encoding="utf-8"))
        sources_by_id = {item.get("id"): item for item in source_cfg.get("sources", [])}
        post = yaml.safe_load((ROOT / ".github" / "workflows" / "post.yml").read_text(encoding="utf-8"))
        job = next(iter(post["jobs"].values()))
        max_scan = int(job["env"]["MAX_CANDIDATES_PER_RUBRIC"])
        age_ids = self._rubric_source_ids()["age_norms"]
        self.assertTrue(all(sources_by_id[i]["type"] == "static" for i in age_ids))
        pool = [url for i in age_ids for url in sources_by_id[i]["urls"]]
        self.assertLessEqual(len(pool), max_scan)

    def test_bilingual_corner_w34_prefers_hearing_and_speech(self):
        self.assertEqual(
            select_topic_plan("bilingual_corner", "2026-W34").preferred_topic_id,
            "hearing_and_speech",
        )

    def test_bilingual_corner_rotation_topics_have_rubric_source_coverage(self):
        topics_cfg = yaml.safe_load((ROOT / "config" / "topics.yml").read_text(encoding="utf-8"))
        rubrics_cfg = yaml.safe_load((ROOT / "config" / "rubrics.yml").read_text(encoding="utf-8"))
        thursday = next(
            item
            for item in rubrics_cfg["audiences"]["parents"]["rubrics"]
            if item.get("id") == "bilingual_corner"
        )
        thursday_sources = set(thursday["sources"])
        for topic_id in RUBRIC_TOPIC_ROTATION["bilingual_corner"]:
            topic_sources = set(topics_cfg["topics"][topic_id]["source_ids"])
            with self.subTest(topic_id=topic_id):
                self.assertTrue(topic_sources & thursday_sources)

    def test_bilingual_corner_hearing_includes_canonical_tier1_screening_source(self):
        source_id = "asha_newborn_hearing_screening"
        expected_url = "https://www.asha.org/Practice-Portal/Professional-Issues/Newborn-Hearing-Screening/"
        source_cfg = yaml.safe_load((ROOT / "config" / "sources.yml").read_text(encoding="utf-8"))
        topics_cfg = yaml.safe_load((ROOT / "config" / "topics.yml").read_text(encoding="utf-8"))
        rubrics_cfg = yaml.safe_load((ROOT / "config" / "rubrics.yml").read_text(encoding="utf-8"))
        sources_by_id = {item.get("id"): item for item in source_cfg.get("sources", [])}
        thursday = next(
            item
            for item in rubrics_cfg["audiences"]["parents"]["rubrics"]
            if item.get("id") == "bilingual_corner"
        )

        self.assertIn(source_id, sources_by_id)
        self.assertEqual(sources_by_id[source_id].get("urls"), [expected_url])
        self.assertIn(source_id, topics_cfg["topics"]["hearing_and_speech"]["source_ids"])
        self.assertIn(source_id, thursday["sources"])
        scientific_domains = source_cfg["quality"]["scientific_domains"]
        self.assertTrue(publisher.is_scientific_domain("asha.org", scientific_domains))

    def test_thursday_config_and_diagnostics_are_topic_aware(self):
        cfg = yaml.safe_load((ROOT / "config" / "rubrics.yml").read_text(encoding="utf-8"))
        self.assertNotIn("#билингвизм", cfg["channel"]["hashtags"])
        thursday = next(
            item
            for item in cfg["audiences"]["parents"]["rubrics"]
            if item.get("id") == "bilingual_corner"
        )
        self.assertEqual(thursday["title"], "Речь в разных ситуациях")
        self.assertEqual(thursday["format"], "bilingual_parents")
        self.assertEqual(thursday["byweekday"], ["TH"])
        self.assertEqual(
            set(thursday["sources"]),
            {
                "asha_multilingual_public",
                "asha_practice_portal_multilingual_service_delivery",
                "colorin_bilingual_parents",
                "hanen_bilingual_myths",
                "healthychildren_bilingual_myths",
                "habilnet_bilingual_parents",
                "cal_dual_language_home_support",
                "docdeti_bilingualism",
                "raisingchildren_bilingual",
                "zerotothree_dual_language",
                "asha_public_speech_sound_disorders",
                "asha_newborn_hearing_screening",
                "asha_developmental_milestones",
                "healthychildren_language_development",
                "hanen_parent_tips",
                "nationwidechildrens_speech_language",
                "naeyc_family_communication",
                "actionforchildren_communication_milestones",
                "gosh_speech_language_12_24_months",
                "kidskey_speech_games",
                "logoportal_latest",
            },
        )
        workflow = (ROOT / ".github" / "workflows" / "post.yml").read_text(encoding="utf-8")
        self.assertIn('default: "auto"', workflow)
        self.assertIn("POST_TOPIC_ID:", workflow)
        source = inspect.getsource(publisher.amain)
        self.assertIn("topic_override={POST_TOPIC_ID}", source)
        self.assertIn("topic={effective_topic_id", source)


class SensitiveSourceFidelityTest(unittest.TestCase):
    def test_age_norms_always_requires_tier1(self):
        self.assertTrue(
            publisher._requires_tier1_source(
                "age_norms",
                "early_communication",
                "Communication milestones by age: at 24 months children may combine words.",
            )
        )

    def test_effective_hearing_topic_requires_tier1(self):
        self.assertTrue(
            publisher._requires_tier1_source(
                "myth_fact",
                "hearing_and_speech",
                "A hearing screening can identify children who need further assessment.",
            )
        )

    def test_developmental_risk_requires_tier1_across_rubrics(self):
        examples = (
            "A child with speech delay may need further assessment.",
            "Regression or loss of skills should be discussed with a clinician.",
            "Ребёнок перестал говорить и потерял навыки.",
        )
        for evidence in examples:
            with self.subTest(evidence=evidence):
                self.assertTrue(
                    publisher._requires_tier1_source("question_week", "early_communication", evidence)
                )

    def test_low_risk_advice_does_not_require_tier1(self):
        self.assertFalse(
            publisher._requires_tier1_source(
                "play_and_speak",
                "vocabulary_phrase",
                "Во время игры называйте знакомые предметы и делайте паузу для ответа ребёнка.",
            )
        )

    def test_generic_development_communication_is_not_age_norms_source_fit(self):
        self.assertFalse(
            publisher._is_age_norms_source_fit(
                "Child development and communication are supported through warm everyday interaction."
            )
        )

    def test_explicit_age_milestone_evidence_is_age_norms_source_fit(self):
        self.assertTrue(
            publisher._is_age_norms_source_fit(
                "Communication milestones by age: at 24 months many children combine two words."
            )
        )

    def test_delay_or_diagnostic_evidence_is_not_age_norms_source_fit(self):
        cases = (
            "Language delay: diagnostic signs and treatment options for toddlers.",
            "Задержка речи: диагностика нарушений речи у детей двух лет.",
        )
        for evidence in cases:
            with self.subTest(evidence=evidence):
                self.assertFalse(publisher._is_age_norms_source_fit(evidence))

    def test_authority_rejection_is_a_soft_skip(self):
        self.assertIn("source_authority_required", publisher.SOFT_SKIP_REASONS)
        self.assertEqual(publisher._skip_kind("source_authority_required"), "soft")

    def test_new_institutional_domains_are_tier1_and_subdomains_match(self):
        domains = publisher.load_scientific_domains()
        for domain in (
            "gosh.nhs.uk",
            "nationwidechildrens.org",
            "blog.cincinnatichildrens.org",
        ):
            with self.subTest(domain=domain):
                self.assertIn(domain, domains)
                self.assertTrue(publisher.is_scientific_domain(domain, domains))
                self.assertTrue(publisher.is_scientific_domain("www." + domain, domains))

    def test_authority_gate_runs_before_llm_and_visual_work(self):
        source = inspect.getsource(publisher.amain)
        gate_at = source.index("if _requires_tier1_source(")
        llm_at = source.index("generate_post_plain_from_evidence_async(")
        visual_at = source.index("build_post_visual(")
        topic_at = source.index("detected_topic_ids = detect_evidence_topics(topic_detection_text)")
        self.assertLess(topic_at, gate_at)
        self.assertLess(gate_at, llm_at)
        self.assertLess(gate_at, visual_at)
        block = source[gate_at:llm_at]
        self.assertIn('note("source_authority_required", canon)', block)
        self.assertIn("continue", block)


class QuestionWeekP2KCoverageTest(unittest.TestCase):
    def _configs(self):
        source_cfg = yaml.safe_load((ROOT / "config" / "sources.yml").read_text(encoding="utf-8"))
        topics_cfg = yaml.safe_load((ROOT / "config" / "topics.yml").read_text(encoding="utf-8"))
        rubrics_cfg = yaml.safe_load((ROOT / "config" / "rubrics.yml").read_text(encoding="utf-8"))
        friday = next(
            item
            for item in rubrics_cfg["audiences"]["parents"]["rubrics"]
            if item.get("id") == "question_week"
        )
        sources_by_id = {item.get("id"): item for item in source_cfg.get("sources", [])}
        return source_cfg, topics_cfg, friday, sources_by_id

    def test_question_week_w34_prefers_vocabulary_phrase(self):
        self.assertEqual(
            select_topic_plan("question_week", "2026-W34").preferred_topic_id,
            "vocabulary_phrase",
        )

    def test_question_week_rotation_topics_have_rubric_source_coverage(self):
        _source_cfg, topics_cfg, friday, _sources_by_id = self._configs()
        friday_sources = set(friday["sources"])
        self.assertEqual(
            RUBRIC_TOPIC_ROTATION["question_week"],
            EXPECTED_NON_MYTH_ROTATIONS["question_week"],
        )
        for topic_id in RUBRIC_TOPIC_ROTATION["question_week"]:
            topic_sources = set(topics_cfg["topics"][topic_id]["source_ids"])
            with self.subTest(topic_id=topic_id):
                self.assertTrue(topic_sources & friday_sources)

    def test_question_week_vocabulary_phrase_includes_canonical_kidskey_source(self):
        _source_cfg, topics_cfg, friday, sources_by_id = self._configs()
        source_id = "kidskey_speech_games"
        self.assertIn(source_id, sources_by_id)
        self.assertIn(source_id, topics_cfg["topics"]["vocabulary_phrase"]["source_ids"])
        for topic_id in ("phonemic_awareness", "grammar", "narrative_speech", "preliteracy"):
            with self.subTest(topic_id=topic_id):
                self.assertIn(source_id, topics_cfg["topics"][topic_id]["source_ids"])
        self.assertIn(source_id, friday["sources"])

    def test_question_week_excludes_runtime_incompatible_mayo_language_source(self):
        _source_cfg, _topics_cfg, friday, sources_by_id = self._configs()
        source_id = "mayoclinic_language_milestones"
        expected_url = "https://www.mayoclinic.org/healthy-lifestyle/infant-and-toddler-health/in-depth/language-development/art-20045163"
        self.assertIn(source_id, sources_by_id)
        self.assertEqual(sources_by_id[source_id].get("urls"), [expected_url])
        self.assertNotIn(source_id, friday["sources"])
        self.assertEqual(len(friday["sources"]), 20)


    def test_question_week_narrative_recovery_adds_asha_parent_source(self):
        _source_cfg, topics_cfg, friday, sources_by_id = self._configs()
        source_id = "asha_parent_narrative_speech"
        expected_urls = [
            "https://www.asha.org/public/speech/development/kindergarten/",
            "https://www.asha.org/public/speech/development/suggestions/",
        ]
        self.assertIn(source_id, sources_by_id)
        self.assertEqual(sources_by_id[source_id].get("type"), "static")
        self.assertEqual(sources_by_id[source_id].get("urls"), expected_urls)
        self.assertIn(source_id, friday["sources"])
        self.assertIn(source_id, topics_cfg["topics"]["narrative_speech"]["source_ids"])
        for topic_id, topic_cfg in topics_cfg["topics"].items():
            if topic_id != "narrative_speech":
                self.assertNotIn(source_id, topic_cfg.get("source_ids", []))



    def test_question_week_narrative_recovery_adds_healthychildren_storytelling_source(self):
        _source_cfg, topics_cfg, friday, sources_by_id = self._configs()
        source_id = "healthychildren_school_readiness_storytelling"
        expected_url = "https://www.healthychildren.org/English/news/Pages/Steps-to-Ensure-School-Readiness-for-All-Children.aspx"
        self.assertIn(source_id, sources_by_id)
        self.assertEqual(sources_by_id[source_id].get("type"), "static")
        self.assertEqual(sources_by_id[source_id].get("urls"), [expected_url])
        self.assertIn(source_id, friday["sources"])
        self.assertIn(source_id, topics_cfg["topics"]["narrative_speech"]["source_ids"])
        for topic_id, topic_cfg in topics_cfg["topics"].items():
            if topic_id != "narrative_speech":
                self.assertNotIn(source_id, topic_cfg.get("source_ids", []))



if __name__ == "__main__":
    unittest.main()
