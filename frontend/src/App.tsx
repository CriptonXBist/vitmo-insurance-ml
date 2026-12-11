import { useState, type FormEvent } from "react";
import "./App.css";

type Prediction = { probability: number };

export default function App() {
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [result, setResult] = useState<Prediction | null>(null);

  async function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    setLoading(true);
    setError("");
    setResult(null);

    const data = new FormData(event.currentTarget);
    const payload = {
      Age: Number(data.get("age")),
      Previously_Insured: Number(data.get("insured")),
      Annual_Premium: Number(data.get("premium")),
      Vintage: Number(data.get("vintage")),
      Region_Code: Number(data.get("region")),
      Policy_Sales_Channel: Number(data.get("channel")),
      Vehicle_Age: data.get("vehicleAge"),
      Vehicle_Damage: data.get("damage"),
      Gender: data.get("gender"),
      Driving_License: data.get("license") === "on" ? 1 : 0,
    };

    try {
      const response = await fetch("/api/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const body = await response.json();

      if (!response.ok) {
        throw new Error(body.detail ?? `Ошибка API: ${response.status}`);
      }
      if (
        typeof body.probability !== "number" ||
        body.probability < 0 ||
        body.probability > 1
      ) {
        throw new Error("API вернул некорректный результат.");
      }
      setResult({ probability: body.probability });
    } catch (reason) {
      setError(
        reason instanceof TypeError
          ? "Не удалось связаться с API. Проверьте, запущен ли сервер."
          : reason instanceof Error
            ? reason.message
            : "Не удалось получить прогноз.",
      );
    } finally {
      setLoading(false);
    }
  }

  return (
    <main className="page">
      <header className="header">
        <a className="logo" href="/">VITMO<span>.</span></a>
        <a className="nav-link" href="#form">Рассчитать вероятность ↗</a>
      </header>

      <section className="hero">
        <div>
          <p className="eyebrow">Умный подход к страхованию</p>
          <h1>Решения,<br />которые <i>понимают</i><br />клиента.</h1>
          <p className="intro">
            Оцените вероятность отклика на предложение автострахования —
            спокойно, быстро и на основе данных.
          </p>
          <a className="button-link" href="#form">Попробовать расчёт →</a>
        </div>
        <div className="hero-art" aria-hidden="true">V</div>
      </section>

      <section className="calculator" id="form">
        <div className="section-heading">
          <div>
            <p className="eyebrow">Персональный расчёт</p>
            <h2>Пара деталей — и готово</h2>
          </div>
          <p>Заполните форму, чтобы получить оценку модели.</p>
        </div>

        <form className="form" onSubmit={submit}>
          <label>Возраст
            <input name="age" type="number" min="18" max="100" defaultValue="35" required />
          </label>
          <label>Страховой взнос в год, ₽
            <input name="premium" type="number" min="0" defaultValue="30000" required />
          </label>
          <label>Страховка ранее
            <select name="insured" defaultValue="0">
              <option value="0">Нет</option><option value="1">Да</option>
            </select>
          </label>
          <label>Возраст автомобиля
            <select name="vehicleAge" defaultValue="1-2 Year">
              <option value="< 1 Year">Меньше года</option>
              <option value="1-2 Year">От 1 до 2 лет</option>
              <option value="> 2 Years">Более 2 лет</option>
            </select>
          </label>
          <label>Были повреждения?
            <select name="damage" defaultValue="Yes">
              <option value="No">Нет</option><option value="Yes">Да</option>
            </select>
          </label>
          <label>Пол клиента
            <select name="gender" defaultValue="Female">
              <option value="Female">Женщина</option><option value="Male">Мужчина</option>
            </select>
          </label>
          <label>Стаж клиента, дней
            <input name="vintage" type="number" min="0" defaultValue="200" required />
          </label>
          <label>Код региона
            <input name="region" type="number" min="0" defaultValue="28" required />
          </label>
          <label>Код канала продаж
            <input name="channel" type="number" min="0" defaultValue="26" required />
          </label>
          <label className="check">
            <input name="license" type="checkbox" defaultChecked />
            Есть действующие водительские права
          </label>

          <button className="submit" disabled={loading}>
            {loading ? "Рассчитываем…" : "Получить оценку →"}
          </button>

          {error && <p className="error" role="alert">{error}</p>}
          {result && (
            <p className="result" role="status">
              Вероятность отклика: {(result.probability * 100).toFixed(1)}%
            </p>
          )}
        </form>
      </section>

      <footer>VITMO · Инструмент поддержки решений</footer>
    </main>
  );
}