'use client';

import { useEffect, useMemo, useState } from 'react';

import example from '../lib/collisionExample.json';
import type { ConjunctionLink, SatellitePosition } from '../lib/api';
import { GlobeView } from './GlobeView';

type Vec3 = [number, number, number];
type Orbiter = { norad_id: number; name: string; frames: number[][] };

const START_SECONDS = -25 * 60;
const PLAY_SECONDS = 14;
const { reroute } = example;
const [iridium, cosmos]: Orbiter[] = example.satellites;
const rerouted: Orbiter = { ...iridium, frames: reroute.frames };

const toPath = (frames: number[][]): Vec3[] => frames.map((f) => [f[0], f[1], f[2]]);
const iridiumPath = toPath(iridium.frames);
const cosmosOrbit = [{ norad_id: cosmos.norad_id, positions_km: toPath(cosmos.frames) }];
const crossing = iridiumPath[-example.first_frame_seconds / example.frame_seconds];
const reroutedPath = reroute.frames.map((f, i) => ({
  t: new Date(Date.parse(example.tca_utc) + (example.first_frame_seconds + i * example.frame_seconds) * 1000).toISOString(),
  position_km: [f[0], f[1], f[2]] as Vec3,
}));

const link: ConjunctionLink = {
  event_id: 0,
  defended_norad_id: iridium.norad_id,
  intruder_norad_id: cosmos.norad_id,
  risk_tier: 'High',
  miss_distance_km: example.miss_distance_km,
};
const links = [link];
const NO_PATH: typeof reroutedPath = [];

// Cubic Hermite between frames, using velocity, keeps the distance readout accurate.
function stateAt(sat: Orbiter, seconds: number): SatellitePosition {
  const h = example.frame_seconds;
  const at = (seconds - example.first_frame_seconds) / h;
  const i = Math.max(0, Math.min(sat.frames.length - 2, Math.floor(at)));
  const u = at - i;
  const [a, b] = [sat.frames[i], sat.frames[i + 1]];
  const position = [0, 1, 2].map(
    (k) =>
      (2 * u ** 3 - 3 * u ** 2 + 1) * a[k] +
      (u ** 3 - 2 * u ** 2 + u) * h * a[k + 3] +
      (3 * u ** 2 - 2 * u ** 3) * b[k] +
      (u ** 3 - u ** 2) * h * b[k + 3]
  ) as Vec3;
  const velocity = [3, 4, 5].map((k) => a[k] + (b[k] - a[k]) * u) as Vec3;
  return { norad_id: sat.norad_id, name: sat.name, position_km: position, velocity_kms: velocity, risk_tier: 'High' };
}

const dot = (a: Vec3, b: Vec3) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const unit = (a: Vec3) => a.map((v) => v / Math.hypot(...a)) as Vec3;
const cross = (a: Vec3, b: Vec3): Vec3 => [
  a[1] * b[2] - a[2] * b[1],
  a[2] * b[0] - a[0] * b[2],
  a[0] * b[1] - a[1] * b[0],
];

// A flat map of the crossing in km, seen from above and oriented like the globe,
// which draws the sky mirrored (it swaps two axes).
const up = unit(crossing);
const across = unit(cross([0, 0, 1], up));
const along = cross(up, across);
function flatten(vector: Vec3): [number, number] {
  return [-dot(vector, across), -dot(vector, along)];
}
function place(state: SatellitePosition) {
  const at = flatten(state.position_km.map((v, k) => v - crossing[k]) as Vec3);
  const [vx, vy] = flatten(state.velocity_kms);
  const speed = Math.hypot(vx, vy);
  return { at, heading: [vx / speed, vy / speed] as [number, number] };
}

function CloseUp({ avoided }: { avoided: boolean }) {
  const end = avoided ? reroute.tca_offset_seconds : 0;
  const first = place(stateAt(avoided ? rerouted : iridium, end));
  const second = place(stateAt(cosmos, end));
  const miss = avoided ? reroute.miss_distance_km : example.miss_distance_km;
  const colour = avoided ? '#66bb6a' : '#7ad6ff';

  return (
    <figure className="example-closeup">
      <figcaption>Closest approach, from above</figcaption>
      <svg viewBox="-12 -12 24 24" role="img" aria-label={`Iridium 33 and Cosmos 2251 pass ${miss.toFixed(1)} km apart`}>
        {[
          { ...first, colour },
          { ...second, colour: '#ff8a8a' },
        ].map(({ at: [x, y], heading: [hx, hy], colour: stroke }) => (
          <g key={stroke} stroke={stroke} fill={stroke}>
            <line x1={x - hx * 40} y1={y - hy * 40} x2={x + hx * 40} y2={y + hy * 40} strokeWidth={0.18} opacity={0.6} />
            <line x1={x} y1={y} x2={x + hx * 2.6} y2={y + hy * 2.6} strokeWidth={0.4} />
            <circle cx={x} cy={y} r={0.62} stroke="none" />
          </g>
        ))}
        {avoided && (
          <line x1={first.at[0]} y1={first.at[1]} x2={second.at[0]} y2={second.at[1]} stroke="#fff" strokeWidth={0.14} strokeDasharray="0.5 0.4" />
        )}
        <path d="M-10.5 9.6 v0.8 h5 v-0.8" fill="none" stroke="#93abc2" strokeWidth={0.14} />
        <text x={-4.9} y={10.7} fill="#93abc2" fontSize={1.5}>5 km</text>
      </svg>
      <strong>{miss.toFixed(1)} km apart</strong>
    </figure>
  );
}

function formatDistance(km: number): string {
  return km < 10 ? `${km.toFixed(2)} km` : `${Math.round(km).toLocaleString('en-GB')} km`;
}

function formatCountdown(seconds: number): string {
  const left = Math.ceil(seconds);
  return `${Math.floor(left / 60)}:${String(left % 60).padStart(2, '0')}`;
}

const formatOdds = (chance: number) => `1 in ${Number((1 / chance).toPrecision(2)).toLocaleString('en-GB')}`;

export function CollisionExample({ onClose }: { onClose: () => void }) {
  const [progress, setProgress] = useState(0); // 0 = start of the replay, 1 = closest approach
  const [playing, setPlaying] = useState(false);
  const [avoided, setAvoided] = useState(false);

  const wantsMotion = () => !window.matchMedia('(prefers-reduced-motion: reduce)').matches;

  useEffect(() => {
    if (wantsMotion()) setPlaying(true);
  }, []);

  useEffect(() => {
    if (!playing) return;
    let last: number | null = null;
    let frame = 0;
    const tick = (now: number) => {
      const elapsed = last === null ? 0 : Math.min((now - last) / 1000, 0.1);
      last = now;
      setProgress((p) => Math.min(1, p + elapsed / PLAY_SECONDS));
      frame = requestAnimationFrame(tick);
    };
    frame = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(frame);
  }, [playing]);

  const finished = progress >= 1;
  useEffect(() => {
    if (finished) setPlaying(false);
  }, [finished]);

  const end = avoided ? reroute.tca_offset_seconds : 0;
  const seconds = START_SECONDS + (end - START_SECONDS) * progress;
  const satellites = useMemo(
    () => [stateAt(avoided ? rerouted : iridium, seconds), stateAt(cosmos, seconds)],
    [avoided, seconds]
  );
  const distance = Math.hypot(...satellites[0].position_km.map((v, k) => v - satellites[1].position_km[k]));
  const result = avoided ? reroute : example;

  function togglePlay() {
    if (finished) setProgress(0);
    setPlaying(!playing);
  }

  function toggleReroute() {
    setAvoided(!avoided);
    // Rejoin shortly before the crossing, where the difference shows.
    setProgress(wantsMotion() ? 0.7 : 1);
    setPlaying(wantsMotion());
  }

  return (
    <div className="example">
      <div className="example-globe">
        <GlobeView
          satellites={satellites}
          links={links}
          orbitPath={iridiumPath}
          relatedOrbits={cosmosOrbit}
          avoidanceCurrentPath={NO_PATH}
          avoidanceDeviatedPath={avoided ? reroutedPath : NO_PATH}
          selectedId={iridium.norad_id}
          onSelect={() => {}}
          showAtRiskOnly={false}
          focus={crossing}
          impact={finished && !avoided ? crossing : undefined}
          exactPositions
        />
      </div>

      <button className="example-close" onClick={onClose}>← Live satellites</button>
      {finished && <CloseUp avoided={avoided} />}

      <section className="example-card" aria-labelledby="example-title">
        <h1 id="example-title">{avoided ? 'How it could have been avoided' : 'The 2009 satellite collision'}</h1>
        {avoided ? (
          <p>
            <b className="cosmos">Cosmos 2251</b> was dead, but <b className="rerouted">Iridium 33</b> could still
            steer. {reroute.direction === 'retrograde' ? 'Slowing it down' : 'Speeding it up'} by just{' '}
            {Math.round(reroute.delta_v_mps * 100)} cm per second, {reroute.burn_lead_hours} hours earlier, would
            have changed when it reached the crossing.
          </p>
        ) : (
          <p>
            On 10 February 2009, <b className="iridium">Iridium 33</b> and <b className="cosmos">Cosmos 2251</b> hit
            each other: the first time two intact satellites had collided by accident. This replays it using orbit
            data from the day before.
          </p>
        )}

        <div className="example-readout">
          <div>
            <span>{finished ? 'Closest approach' : 'Time to closest approach'}</span>
            <strong>
              {finished
                ? new Date(Date.parse(example.tca_utc) + end * 1000).toISOString().slice(11, 19) + ' UTC'
                : formatCountdown(end - seconds)}
            </strong>
          </div>
          <div>
            <span>Predicted distance apart</span>
            <strong>{formatDistance(distance)}</strong>
          </div>
        </div>

        <div className="example-controls">
          <button onClick={togglePlay}>{playing ? 'Pause' : finished ? 'Replay' : 'Play'}</button>
          <input
            type="range"
            min={0}
            max={1}
            step={0.002}
            value={progress}
            aria-label="Time before closest approach"
            aria-valuetext={finished ? 'Closest approach' : `${formatCountdown(end - seconds)} before closest approach`}
            onChange={(e) => {
              setPlaying(false);
              setProgress(Number(e.target.value));
            }}
          />
        </div>

        <dl>
          <div><dt>Risk</dt><dd><span className={`badge ${result.risk_tier.toLowerCase()}`}>{result.risk_tier}</span></dd></div>
          <div><dt>Predicted miss</dt><dd>{result.miss_distance_km.toFixed(1)} km</dd></div>
          <div><dt>Closing speed</dt><dd>{example.relative_speed_kms.toFixed(1)} km/s</dd></div>
          <div><dt>Collision chance</dt><dd>{formatOdds(result.pc_foster)}</dd></div>
        </dl>

        <button className="btn-accent example-reroute" onClick={toggleReroute}>
          {avoided ? '← Show what happened' : 'Reroute Iridium 33 →'}
        </button>

        <p className="example-note">
          {avoided
            ? 'Worked out by OrbitGuard’s planner. The estimated chance only halves because public orbit data is imprecise; real operators use better tracking.'
            : 'The prediction was a near miss, but they hit. Public orbit data can be off by a kilometre or more, so any pass this close counts as high risk.'}
        </p>
      </section>
    </div>
  );
}
