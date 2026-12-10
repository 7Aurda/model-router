# Песочница для прогонов: Inspect AI и microsandbox

Снято 09.12.2026, из источника (страницы ниже).

- Inspect AI сам знает только 2 песочницы: `docker` и `local` (без изоляции). Внешние пакеты: k8s, daytona, modal, proxmox, vagrant, openshell. **microsandbox среди них нет**, готового пакета не нашлось.
- Свою песочницу можно подключить: класс от `SandboxEnvironment` + декоратор `@sandboxenv`, регистрация через entry point `[project.entry-points.inspect_ai]`. Обёртка microsandbox так возможна — не проверено, это работа.
- Docker-песочница Inspect: нужен Docker ≥ 24.0.6 и Compose ≥ 2.21.0, Linux-контейнеры. Про Windows/Docker Desktop документация молчит — у нас Docker Desktop 29.9.3, проверяется пробой.
- microsandbox (github.com/superradcompany/microsandbox): microVM, Linux/macOS/Windows (Windows — нужен WHP), образы OCI из Docker Hub; сам вендор пишет «beta… expect breaking changes».

Вывод: для сравнения моделей первым пробуем встроенный `docker` Inspect (ноль своей обвязки). microsandbox — для Hermes и для случая, если Docker-песочница на Windows не заработает; тогда пишем обёртку.

Источники: inspect.aisi.org.uk/sandboxing.html, inspect.aisi.org.uk/extensions-sandboxes.html, github.com/superradcompany/microsandbox.
