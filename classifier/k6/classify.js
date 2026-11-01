import { check } from 'k6';
import http from 'k6/http';

// Alternative zum Python-Lasttest:
//   docker compose --profile load run --rm k6
// Mit `-o experimental-prometheus-rw` (im docker-compose.yml gesetzt) landen die
// k6-Metriken zusätzlich in Prometheus – Client-Latenz und Service-Metriken im
// selben Dashboard.
const BASE_URL = __ENV.BASE_URL || 'http://localhost:8080';

// Ein Satz pro Label → Panel „Kommentare nach Label“ bekommt eine echte Verteilung.
const COMMENTS = [
  'Der Artikel ist gut recherchiert, aber die Schlussfolgerung stimmt nicht.',
  'Genau meine Meinung, endlich sagt es mal jemand.',
  'Klar, die Regierung hat sicher alles geplant. /s',
  'Wer kocht eigentlich am Sonntag? Hat hier jemand ein Rezept?',
  'Ich habe den Artikel nicht gelesen, aber ich bin trotzdem dagegen.',
  'Die Wahl wurde von drei Firmen gesteuert, das weiss doch jeder.',
];

export const options = {
  scenarios: {
    classify: {
      executor: 'constant-arrival-rate',
      rate: 8,
      timeUnit: '1s',
      duration: '2m',
      preAllocatedVUs: 16,
      maxVUs: 32,
    },
  },
  thresholds: {
    http_req_duration: ['p(95)<15000'],
    http_req_failed: ['rate<0.05'],
  },
};

export default function () {
  const res = http.post(
    `${BASE_URL}/classify`,
    JSON.stringify({ comment: COMMENTS[__ITER % COMMENTS.length] }),
    { headers: { 'Content-Type': 'application/json' } }
  );

  check(res, {
    'status 200': (r) => r.status === 200,
    'has label': (r) => r.json('label') !== '',
    'has score': (r) => r.json('score') > 0,
  });
}
