import pytest

from trailai.reader import (
    RawDetection,
    RawPrediction,
)


@pytest.fixture
def classified_detection() -> RawDetection:
    return {
        "category": "1",
        "label": "animal",
        "conf": 0.7834,
        "bbox": [0.7188, 0.8047, 0.1196, 0.1309],
        "raw_classifications": {
            "classes": [
                "1db1c6e2-2ea9-45a6-ab69-a730133298eb;mammalia;rodentia;sciuridae;tamias;striatus;eastern chipmunk",
                "e4d1e892-0e4b-475a-a8ac-b5c3502e0d55;mammalia;rodentia;sciuridae;;;sciuridae family",
            ],
            "scores": [0.9674, 0.0211],
        },
        "processed_classification": {
            "class": "1db1c6e2-2ea9-45a6-ab69-a730133298eb;mammalia;rodentia;sciuridae;tamias;striatus;eastern chipmunk",
            "score": 0.9674,
            "source": "classifier",
        },
    }


@pytest.fixture
def blank_detection() -> RawDetection:
    return {
        "category": "1",
        "label": "animal",
        "conf": 0.1088,
        "bbox": [0.1734, 0.4926, 0.0479, 0.0806],
        "raw_classifications": {
            "classes": [
                "f1856211-cfb7-4a5b-9158-c0f72fd09ee6;;;;;;blank",
                "264e0846-be86-495b-8c64-30da2118694c;mammalia;primates;cercopithecidae;macaca;nemestrina;southern pig-tailed macaque",
            ],
            "scores": [0.958, 0.0121],
        },
        "processed_classification": {
            "class": "f1856211-cfb7-4a5b-9158-c0f72fd09ee6;;;;;;blank",
            "score": 0.958,
            "source": "classifier",
        },
    }


@pytest.fixture
def unclassified_detection() -> RawDetection:
    return {
        "category": "1",
        "label": "animal",
        "conf": 0.9156,
        "bbox": [0.5771, 0.4681, 0.3999, 0.2799],
        "raw_classifications": {
            "classes": [
                "ac0e8ba7-7261-4d17-8645-11ed3d02165a;mammalia;carnivora;canidae;vulpes;vulpes;red fox",
                "ffe603fc-4920-4302-96d0-65f708bd5b2d;mammalia;carnivora;canidae;urocyon;cinereoargenteus;grey fox",
            ],
            "scores": [0.9848, 0.0056],
        },
    }


@pytest.fixture
def no_cv_detection() -> RawDetection:
    return {
        "category": "1",
        "label": "animal",
        "conf": 0.4346,
        "bbox": [0.9199, 0.7747, 0.0781, 0.0729],
        "raw_classifications": {
            "classes": [
                "f1856211-cfb7-4a5b-9158-c0f72fd09ee6;;;;;;blank",
                "e4d1e892-0e4b-475a-a8ac-b5c3502e0d55;mammalia;rodentia;sciuridae;;;sciuridae family",
            ],
            "scores": [0.9251, 0.025],
        },
        "processed_classification": {
            "class": "f2efdae9-efb8-48fb-8a91-eccf79ab4ffb;no cv result;no cv result;no cv result;no cv result;no cv result;no cv result",
            "score": 0.9251,
            "source": "classifier",
        },
    }


@pytest.fixture
def failed_image() -> RawPrediction:
    return {
        "filepath": "input/124125.jpg",
        "failures": ["DETECTOR"],
        "model_version": "4.0.3a",
    }


@pytest.fixture
def prediction() -> RawPrediction:
    return {
        "filepath": "input/1159.jpg",
        "detections": [
            {
                "category": "1",
                "label": "animal",
                "conf": 0.7834,
                "bbox": [0.7188, 0.8047, 0.1196, 0.1309],
                "raw_classifications": {
                    "classes": [
                        "1db1c6e2-2ea9-45a6-ab69-a730133298eb;mammalia;rodentia;sciuridae;tamias;striatus;eastern chipmunk",
                        "e4d1e892-0e4b-475a-a8ac-b5c3502e0d55;mammalia;rodentia;sciuridae;;;sciuridae family",
                    ],
                    "scores": [0.9674, 0.0211],
                },
                "processed_classification": {
                    "class": "1db1c6e2-2ea9-45a6-ab69-a730133298eb;mammalia;rodentia;sciuridae;tamias;striatus;eastern chipmunk",
                    "score": 0.9674,
                    "source": "classifier",
                },
            },
            {
                "category": "1",
                "label": "animal",
                "conf": 0.0106,
                "bbox": [0.2051, 0.6595, 0.1108, 0.1113],
            },
            {
                "category": "1",
                "label": "animal",
                "conf": 0.6637,
                "bbox": [0.5225, 0.4434, 0.0576, 0.1022],
                "raw_classifications": {
                    "classes": [
                        "d372cda5-a8ca-4b7b-97ed-4e4fab9c9b4b;mammalia;artiodactyla;suidae;sus;scrofa;wild boar",
                        "436ddfdd-bc43-44c3-a25d-34671d3430a0;mammalia;carnivora;ursidae;ursus;americanus;american black bear",
                    ],
                    "scores": [0.1991, 0.1657],
                },
                "processed_classification": {
                    "class": "1f689929-883d-4dae-958c-3d57ab5b6c16;;;;;;animal",
                    "score": 0.6637,
                    "source": "detector",
                },
            },
        ],
        "model_version": "4.0.3a",
    }


@pytest.fixture
def invalid_prediction() -> dict[str, object]:
    return {
        "filepath": "input/1159.jpg",
        "detections": [
            {
                "label": "animal",
                "bbox": [0.7188, 0.8047, 0.1196, 0.1309],
                "raw_classifications": {
                    "classes": [
                        "1db1c6e2-2ea9-45a6-ab69-a730133298eb;mammalia;rodentia;sciuridae;tamias;striatus;eastern chipmunk",
                        "e4d1e892-0e4b-475a-a8ac-b5c3502e0d55;mammalia;rodentia;sciuridae;;;sciuridae family",
                    ],
                },
                "processed_classification": {
                    "class": "1db1c6e2-2ea9-45a6-ab69-a730133298eb;mammalia;rodentia;sciuridae;tamias;striatus;eastern chipmunk",
                    "score": 0.9674,
                    "source": "classifier",
                },
            },
            {
                "category": "1",
                "conf": 0.0106,
                "bbox": [0.2051, 0.6595, 0.1108, 0.1113],
            },
            {
                "category": "1",
                "label": "animal",
                "bbox": [0.5225, 0.4434, 0.0576, 0.1022],
                "processed_classification": {
                    "class": "1f689929-883d-4dae-958c-3d57ab5b6c16;;;;;;animal",
                    "source": "detector",
                },
            },
        ],
        "model_version": "4.0.3a",
    }


@pytest.fixture
def small_full_prediction() -> dict[str, object]:
    return {
        "info": {"format_version": "20261015"},
        "predictions": [
            {
                "filepath": "input_test/1600.jpg",
                "detections": [
                    {
                        "category": "1",
                        "label": "animal",
                        "conf": 0.7391,
                        "bbox": [0.5698, 0.6979, 0.0557, 0.0736],
                        "raw_classifications": {
                            "classes": [
                                "b1352069-a39c-4a84-a949-60044271c0c1;aves;;;;;bird",
                                "a92f5ecb-13d3-44b1-837f-d085d2e2ea19;aves;columbiformes;columbidae;;;columbidae family",
                            ],
                            "scores": [0.9506, 0.0134],
                        },
                        "processed_classification": {
                            "class": "b1352069-a39c-4a84-a949-60044271c0c1;aves;;;;;bird",
                            "score": 0.9506,
                            "source": "classifier",
                        },
                    }
                ],
                "model_version": "4.0.3a",
            }
        ],
    }
