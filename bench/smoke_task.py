from inspect_ai import Task, task
from inspect_ai.dataset import Sample
from inspect_ai.scorer import includes
from inspect_ai.solver import generate

@task
def smoke():
    return Task(dataset=[Sample(input="Сколько будет 17*3? Ответь только числом.", target="51"),
                         Sample(input="Столица Франции? Одно слово.", target="Париж")],
                solver=generate(), scorer=includes())
