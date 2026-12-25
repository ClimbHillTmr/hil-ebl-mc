(() => {
  'use strict';

  const NA_AVOGADRO = 6.02214076e23;

  const PRESETS = {
    hsq: {
      key: 'hsq',
      shortName: 'HSQ',
      nameZh: 'HSQ 笼状氢倍半硅氧烷',
      nameEn: 'HSQ T8 silsesquioxane cage',
      formulaPlain: 'H8Si8O12',
      formulaDisplay: 'H₈Si₈O₁₂',
      molarMass: 424.74,
      totalElectrons: 168.0,
      rho: 1.40,
      a0: 0.80,
      sites: 8,
      siteLabel: '8 Si-H',
      zEff: 10.8,
      heStopEvNm: 108.0,
      eStop30EvNm: 1.52,
      eStop100EvNm: 0.62,
      actEv: 8.0,
      seRangeNm: 1.35,
      deltaRangeNm: 7.5,
      modulusMPa: 650.0,
      defaultH: 25,
      doi: '10.1116/1.3182742'
    },
    sn12_oxo: {
      key: 'sn12_oxo',
      shortName: 'Sn₁₂-Oxo',
      nameZh: 'Sn₁₂-Oxo 锡氧分子团簇',
      nameEn: 'Sn₁₂-Oxo metal-oxo cluster',
      formulaPlain: 'C48H116O22Sn12',
      formulaDisplay: 'C₄₈H₁₁₆O₂₂Sn₁₂',
      molarMass: 2469.94,
      totalElectrons: 1180.0,
      rho: 1.90,
      a0: 1.30,
      sites: 12,
      siteLabel: '12 Bu-Sn',
      zEff: 23.4,
      heStopEvNm: 146.0,
      eStop30EvNm: 1.94,
      eStop100EvNm: 0.80,
      actEv: 6.8,
      seRangeNm: 1.15,
      deltaRangeNm: 6.2,
      modulusMPa: 520.0,
      defaultH: 25,
      doi: '10.1063/5.0239120'
    },
    pmma: {
      key: 'pmma',
      shortName: 'PMMA',
      nameZh: 'PMMA 有机高分子参比',
      nameEn: 'PMMA organic polymer reference',
      formulaPlain: '(C5H8O2)8',
      formulaDisplay: '(C₅H₈O₂)₈',
      molarMass: 800.96,
      totalElectrons: 432.0,
      rho: 1.19,
      a0: 1.04,
      sites: 8,
      siteLabel: '8 ester',
      zEff: 6.2,
      heStopEvNm: 88.0,
      eStop30EvNm: 1.31,
      eStop100EvNm: 0.53,
      actEv: 11.5,
      seRangeNm: 1.85,
      deltaRangeNm: 9.4,
      modulusMPa: 280.0,
      defaultH: 30,
      doi: '10.1016/j.ultramic.2016.05.010'
    }
  };

  const SKINS = {
    light: {
      ground: '#FFFFFF',
      ink: '#111111',
      secondary: '#575B5F',
      hairline: '#D8DCE0',
      hil: '#C93B0B',
      ebl: '#0B57D0',
      spur: '#6E747A',
      muted: '#8C9196'
    },
    dark: {
      ground: '#0B0D11',
      ink: '#F2F4F7',
      secondary: '#9AA0A6',
      hairline: '#232832',
      hil: '#FF7847',
      ebl: '#669DF6',
      spur: '#7E8691',
      muted: '#68707C'
    }
  };

  const FONT_SANS = "'DM Sans', -apple-system, BlinkMacSystemFont, 'Segoe UI', 'PingFang SC', sans-serif";

  const state = {
    lang: 'zh',
    theme: document.documentElement.dataset.theme === 'dark' ? 'dark' : 'light',
    activeTab: 'spatial',
    presetKey: 'hsq',
    eblKeV: 30,
    zoom: 'nano',
    thicknessNm: 25,
    cadWidthNm: 8,
    doseMult: 3.0,
    seed: 20261223,
    hoverDepthFrac: null,
    lastSim: null
  };

  const $ = (sel) => document.querySelector(sel);
  const $$ = (sel) => [...document.querySelectorAll(sel)];

  function activeSkin() {
    return SKINS[state.theme] || SKINS.light;
  }

  function esc(str) {
    return String(str)
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;');
  }

  function sup10(expInt) {
    return `10<tspan dy="-5" font-size="10">${expInt}</tspan><tspan dy="5">&#8203;</tspan>`;
  }

  function mulberry32(seed) {
    let a = seed >>> 0;
    return function () {
      a |= 0;
      a = (a + 0x6d2b79f5) | 0;
      let t = Math.imul(a ^ (a >>> 15), 1 | a);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }

  function randNormal(rng) {
    const u1 = Math.max(1e-12, rng());
    const u2 = rng();
    return Math.sqrt(-2.0 * Math.log(u1)) * Math.cos(2.0 * Math.PI * u2);
  }

  function randPoisson(mean, rng) {
    if (mean <= 0) return 0;
    if (mean > 45) {
      return Math.max(0, Math.round(mean + Math.sqrt(mean) * randNormal(rng)));
    }
    const L = Math.exp(-mean);
    let k = 0;
    let p = 1.0;
    do {
      k++;
      p *= rng();
    } while (p > L);
    return k - 1;
  }

  function radix2FFT(re, im) {
    const n = re.length;
    for (let i = 1, j = 0; i < n; i++) {
      let bit = n >> 1;
      for (; j & bit; bit >>= 1) j ^= bit;
      j ^= bit;
      if (i < j) {
        const tr = re[i]; re[i] = re[j]; re[j] = tr;
        const ti = im[i]; im[i] = im[j]; im[j] = ti;
      }
    }
    for (let len = 2; len <= n; len <<= 1) {
      const ang = (-2.0 * Math.PI) / len;
      const wlenRe = Math.cos(ang);
      const wlenIm = Math.sin(ang);
      for (let i = 0; i < n; i += len) {
        let wRe = 1.0;
        let wIm = 0.0;
        for (let j = 0; j < len / 2; j++) {
          const uRe = re[i + j];
          const uIm = im[i + j];
          const vRe = re[i + j + len / 2] * wRe - im[i + j + len / 2] * wIm;
          const vIm = re[i + j + len / 2] * wIm + im[i + j + len / 2] * wRe;
          re[i + j] = uRe + vRe;
          im[i + j] = uIm + vIm;
          re[i + j + len / 2] = uRe - vRe;
          im[i + j + len / 2] = uIm - vIm;
          const nextWRe = wRe * wlenRe - wIm * wlenIm;
          wIm = wRe * wlenIm + wIm * wlenRe;
          wRe = nextWRe;
        }
      }
    }
  }

  function cAdd(a, b) { return [a[0] + b[0], a[1] + b[1]]; }
  function cSub(a, b) { return [a[0] - b[0], a[1] - b[1]]; }
  function cMul(a, b) { return [a[0] * b[0] - a[1] * b[1], a[0] * b[1] + a[1] * b[0]]; }
  function cDiv(a, b) {
    const den = Math.max(1e-30, b[0] * b[0] + b[1] * b[1]);
    return [(a[0] * b[0] + a[1] * b[1]) / den, (a[1] * b[0] - a[0] * b[1]) / den];
  }
  function cExp(z) {
    const ea = Math.exp(Math.max(-80, Math.min(80, z[0])));
    return [ea * Math.cos(z[1]), ea * Math.sin(z[1])];
  }
  function cSqrt(z) {
    const r = Math.hypot(z[0], z[1]);
    const re = Math.sqrt(0.5 * Math.max(0, r + z[0]));
    const im = (z[1] >= 0 ? 1 : -1) * Math.sqrt(0.5 * Math.max(0, r - z[0]));
    return [re, im];
  }

  function computeParrattXrr(preset, filmThicknessNm, roughnessNm = 0.50) {
    const lambdaNm = 0.15406;
    const rENm = 2.8179403262e-6;
    const nEFilm = preset.rho * 1e-21 * NA_AVOGADRO * (preset.totalElectrons / preset.molarMass);
    const nESi = 2.33 * 1e-21 * NA_AVOGADRO * (14.0 / 28.085);
    const deltaF = ((lambdaNm * lambdaNm) / (2.0 * Math.PI)) * rENm * nEFilm;
    const deltaS = ((lambdaNm * lambdaNm) / (2.0 * Math.PI)) * rENm * nESi;

    const n0Sq = [1.0, 0.0];
    const n1 = [1.0 - deltaF, deltaF * 0.015];
    const n2 = [1.0 - deltaS, deltaS * 0.024];
    const n1Sq = cMul(n1, n1);
    const n2Sq = cMul(n2, n2);
    const k0 = (2.0 * Math.PI) / lambdaNm;

    const nPts = 180;
    const twoTheta = new Float64Array(nPts);
    const refl = new Float64Array(nPts);

    for (let i = 0; i < nPts; i++) {
      const angDeg = 0.20 + (i / (nPts - 1)) * 3.40;
      twoTheta[i] = angDeg;
      const th = (0.5 * angDeg * Math.PI) / 180.0;
      const cos2 = [Math.cos(th) * Math.cos(th), 0.0];

      const kz0 = cMul([k0, 0], cSqrt(cSub(n0Sq, cos2)));
      const kz1 = cMul([k0, 0], cSqrt(cSub(n1Sq, cos2)));
      const kz2 = cMul([k0, 0], cSqrt(cSub(n2Sq, cos2)));

      const damp01 = cExp(cMul([-2.0 * roughnessNm * roughnessNm, 0], cMul(kz0, kz1)));
      const damp12 = cExp(cMul([-2.0 * roughnessNm * roughnessNm, 0], cMul(kz1, kz2)));

      const r01 = cMul(cDiv(cSub(kz0, kz1), cAdd(kz0, kz1)), damp01);
      const r12 = cMul(cDiv(cSub(kz1, kz2), cAdd(kz1, kz2)), damp12);
      const phase = cExp([-2.0 * kz1[1] * filmThicknessNm, 2.0 * kz1[0] * filmThicknessNm]);

      const num = cAdd(r01, cMul(r12, phase));
      const den = cAdd([1.0, 0.0], cMul(r01, cMul(r12, phase)));
      const rTot = cDiv(num, den);
      refl[i] = Math.max(1e-8, Math.min(1.0, rTot[0] * rTot[0] + rTot[1] * rTot[1]));
    }

    const thetaCDeg = (Math.sqrt(2.0 * deltaF) * 180.0) / Math.PI;
    return { twoTheta, refl, thetaCDeg, twoThetaCDeg: 2.0 * thetaCDeg };
  }

  function simulateTracks(preset, hNm, eblKeV, seed) {
    const rng = mulberry32(seed ^ 0x9e3779b9);

    function rotate3D(dir, theta, phi) {
      const [x, y, z] = dir;
      let tx, ty, tz;
      if (Math.abs(z) < 0.9) {
        const n = Math.hypot(x, y) || 1;
        tx = -y / n; ty = x / n; tz = 0;
      } else {
        const n = Math.hypot(y, z) || 1;
        tx = 0; ty = -z / n; tz = y / n;
      }
      const nx = y * tz - z * ty;
      const ny = z * tx - x * tz;
      const nz = x * ty - y * tx;
      const c = Math.cos(theta);
      const a = Math.sin(theta) * Math.cos(phi);
      const b = Math.sin(theta) * Math.sin(phi);
      const ox = c * x + a * tx + b * nx;
      const oy = c * y + a * ty + b * ny;
      const oz = c * z + a * tz + b * nz;
      const len = Math.hypot(ox, oy, oz) || 1;
      return [ox / len, oy / len, oz / len];
    }

    function sampleRutherfordTheta(alpha, u) {
      const cosT = Math.max(-1, Math.min(1, 1.0 - (2.0 * alpha * u) / (1.0 + alpha - u)));
      return Math.acos(cosT);
    }

    function addSeSpur(spurs, x0, z0, maxSteps, stepNm, hBound, r) {
      let sx = x0;
      let sz = z0;
      const seg = [[sx, sz]];
      let ang = r() * Math.PI * 2;
      for (let s = 0; s < maxSteps; s++) {
        ang += (r() - 0.5) * 1.9;
        const ds = stepNm * (0.4 + 0.9 * r());
        sx += Math.cos(ang) * ds;
        sz += Math.sin(ang) * ds;
        if (sz < 0) break;
        seg.push([sx, Math.min(hBound * 2.5, sz)]);
      }
      if (seg.length >= 2) spurs.push(seg);
    }

    const heTracks = [];
    const heSpurs = [];
    let heBsCount = 0;
    const nHe = 120;

    for (let i = 0; i < nHe; i++) {
      let x = randNormal(rng) * 0.45;
      let y = randNormal(rng) * 0.45;
      let z = 0;
      let dir = [0, 0, 1];
      let E = 30000.0;
      const pts = [[x, z]];
      let backscattered = false;
      for (let step = 0; step < 160; step++) {
        const inFilm = z < hNm;
        const ds = inFilm ? 2.0 : 5.5;
        x += dir[0] * ds;
        y += dir[1] * ds;
        z += dir[2] * ds;
        if (inFilm && i < 28 && rng() < 0.45) {
          addSeSpur(heSpurs, x, z, 3, preset.seRangeNm * 0.45, hNm, rng);
        }
        pts.push([x, z]);
        const stop = inFilm ? preset.heStopEvNm : 96.0;
        E -= stop * ds;
        const zTgt = inFilm ? preset.zEff : 14.0;
        const alpha = 1.4e-4 * Math.pow(zTgt, 0.67) * (30000.0 / Math.max(E, 600.0));
        const mfpScale = Math.min(1.0, ds * (0.04 + 0.008 * zTgt));
        if (rng() < mfpScale) {
          const theta = sampleRutherfordTheta(alpha, rng());
          dir = rotate3D(dir, theta, rng() * Math.PI * 2);
        }
        if (z < 0) {
          backscattered = true;
          heBsCount++;
          break;
        }
        if (E < 400 || z > 540) break;
      }
      if (i < 46) heTracks.push({ pts, backscattered });
    }

    const eTracks = [];
    const eSpurs = [];
    let eBsCount = 0;
    const nE = 160;
    const e0 = eblKeV * 1000.0;
    const eStopFilm = eblKeV > 50 ? preset.eStop100EvNm : preset.eStop30EvNm;
    const maxDepth = eblKeV > 50 ? 38000.0 : 5800.0;

    for (let i = 0; i < nE; i++) {
      let x = randNormal(rng) * 0.45;
      let y = randNormal(rng) * 0.45;
      let z = 0;
      let dir = [0, 0, 1];
      let E = e0;
      const pts = [[x, z]];
      let backscattered = false;
      for (let step = 0; step < 320; step++) {
        const inFilm = z >= 0 && z < hNm;
        const eKeV = Math.max(0.5, E / 1000.0);
        const zTgt = inFilm ? preset.zEff : 14.0;
        const alpha = 3.4e-3 * Math.pow(zTgt, 0.67) / eKeV;
        const sigScale = inFilm ? (preset.rho / 2.33) : 1.0;
        const lambdaNm = Math.max(
          inFilm ? 2.5 : 8.0,
          (1.25 * eKeV) / Math.max(0.15, sigScale * Math.pow(zTgt / 14.0, 1.35))
        );
        const ds = Math.min(inFilm ? 8.0 : (eblKeV > 50 ? 360.0 : 90.0), -Math.log(Math.max(1e-6, rng())) * lambdaNm);
        if (inFilm && i < 36 && rng() < (eblKeV > 50 ? 0.14 : 0.24)) {
          addSeSpur(eSpurs, x, z, 4, preset.deltaRangeNm * 0.32, hNm, rng);
        }
        x += dir[0] * ds;
        y += dir[1] * ds;
        z += dir[2] * ds;
        pts.push([x, z]);
        const stop = inFilm ? eStopFilm : (eblKeV > 50 ? 0.72 : 1.75);
        E -= stop * ds * Math.pow(e0 / Math.max(E, 800.0), 0.72);
        const theta = sampleRutherfordTheta(alpha, rng());
        dir = rotate3D(dir, theta, rng() * Math.PI * 2);
        if (z < 0) {
          backscattered = true;
          eBsCount++;
          break;
        }
        if (E < 600 || z > maxDepth) break;
      }
      if (i < 58) eTracks.push({ pts, backscattered });
    }

    return {
      heTracks,
      heSpurs,
      eTracks,
      eSpurs,
      etaHe: heBsCount / nHe,
      etaE: eBsCount / nE
    };
  }

  function computeContrastCurves(preset, hNm, eblKeV) {
    const eStop = eblKeV > 50 ? preset.eStop100EvNm : preset.eStop30EvNm;
    const effHeEv = preset.heStopEvNm * 1.14;
    const effEEv = eStop * (eblKeV > 50 ? 0.91 : 0.89);

    const critEvPerNm3 = (preset.actEv * 2.15) / Math.pow(preset.a0, 3);
    const d50HePart = (critEvPerNm3 / effHeEv) * (1.0 + 0.008 * (hNm - 25.0));
    const d50EPart = (critEvPerNm3 / effEEv) * (1.0 + 0.005 * (hNm - 25.0));
    const gammaHe = 2.65 + 0.08 * (preset.sites - 8);
    const gammaE = 2.35 + 0.07 * (preset.sites - 8);

    const dosesUc = [];
    const nrtHe = [];
    const nrtE = [];
    const d50HeUc = d50HePart * 16.02176634;
    const d50EUc = d50EPart * 16.02176634;

    for (let i = 0; i < 72; i++) {
      const logD = -0.5 + (i / 71) * 4.5;
      const dUc = Math.pow(10, logD);
      dosesUc.push(dUc);
      nrtHe.push(1.0 / (1.0 + Math.pow(d50HeUc / dUc, gammaHe * 1.45)));
      nrtE.push(1.0 / (1.0 + Math.pow(d50EUc / dUc, gammaE * 1.45)));
    }
    const d85HePart = d50HePart * Math.pow(0.85 / 0.15, 1.0 / (gammaHe * 1.45));
    const d85EPart = d50EPart * Math.pow(0.85 / 0.15, 1.0 / (gammaE * 1.45));

    return {
      dosesUc,
      nrtHe,
      nrtE,
      d50HeUc,
      d50EUc,
      d85HePart,
      d85EPart,
      d85HeUc: d85HePart * 16.02176634,
      d85EUc: d85EPart * 16.02176634,
      sensRatio: d50EUc / d50HeUc
    };
  }

  function simulate3DPercolationLine(preset, hNm, cadW, fluencePartNm2, isElectron, eblKeV, seed) {
    const rng = mulberry32(seed);
    const aLat = Math.max(0.9, preset.a0);
    const nx = 36;
    const ny = 64;
    const nz = Math.max(10, Math.min(26, Math.round(hNm / aLat)));
    const pitchX = Math.max(0.65, (cadW + 14.0) / nx);
    const pitchY = 1.0;
    const pitchZ = hNm / nz;

    const total = nz * ny * nx;
    const energy = new Float64Array(total);
    const lineLen = ny * pitchY;
    const meanPart = fluencePartNm2 * cadW * lineLen;
    const nIncident = randPoisson(meanPart, rng);

    const stopEvNm = isElectron
      ? (eblKeV > 50 ? preset.eStop100EvNm : preset.eStop30EvNm)
      : preset.heStopEvNm;
    const coreBlurNm = isElectron ? (eblKeV > 50 ? 0.95 : 1.35) : Math.max(0.75, preset.seRangeNm * 0.72);
    const bsHaloWeight = isElectron ? (eblKeV > 50 ? 0.09 : 0.22) : 0.015;

    const maxSampled = 1800;
    const weightScale = nIncident > maxSampled ? (nIncident / maxSampled) : 1.0;
    const count = Math.min(nIncident, maxSampled);

    for (let p = 0; p < count; p++) {
      const x0 = (rng() - 0.5) * cadW + randNormal(rng) * 0.45;
      const y0 = rng() * lineLen;
      if (isElectron && rng() < (eblKeV > 50 ? 0.52 : 0.32)) continue;

      const iy = Math.floor(y0 / pitchY) & (ny - 1);
      for (let iz = 0; iz < nz; iz++) {
        const zFrac = (iz + 0.5) / nz;
        const spread = coreBlurNm + (isElectron ? (eblKeV > 50 ? 0.25 : 0.85) * zFrac : 0.32 * zFrac);
        const hitX = x0 + randNormal(rng) * spread * 0.55;
        const ixCenter = Math.round(hitX / pitchX + nx * 0.5);
        const eDep = stopEvNm * pitchZ * weightScale * (0.65 + 0.7 * rng());

        for (let dx = -2; dx <= 2; dx++) {
          const ix = ixCenter + dx;
          if (ix < 0 || ix >= nx) continue;
          const distNm = (ix - nx * 0.5) * pitchX - hitX;
          const kW = Math.exp(-0.5 * (distNm * distNm) / (spread * spread));
          energy[(iz * ny + iy) * nx + ix] += eDep * kW * 0.42;
        }
        if (bsHaloWeight > 0.03 && zFrac > 0.35 && rng() < 0.25) {
          const bx = Math.round((x0 + randNormal(rng) * 4.5) / pitchX + nx * 0.5);
          if (bx >= 0 && bx < nx) {
            energy[(iz * ny + iy) * nx + bx] += eDep * bsHaloWeight * (0.5 + 0.5 * zFrac);
          }
        }
      }
    }

    const active = new Uint8Array(total);
    const voxelVolRatio = (pitchX * pitchY * pitchZ) / Math.pow(preset.a0, 3);
    const eCrit = preset.actEv * 1.45 * Math.max(0.55, voxelVolRatio);

    for (let idx = 0; idx < total; idx++) {
      const pAct = 1.0 - Math.exp(-Math.pow(energy[idx] / eCrit, 1.35));
      if (rng() < pAct) active[idx] = 1;
    }

    const parent = new Int32Array(total + 1);
    const anchorRoot = total;
    for (let i = 0; i <= total; i++) parent[i] = i;

    function find(i) {
      let r = i;
      while (parent[r] !== r) r = parent[r];
      let c = i;
      while (c !== r) {
        const nxt = parent[c];
        parent[c] = r;
        c = nxt;
      }
      return r;
    }

    function unite(a, b) {
      const ra = find(a);
      const rb = find(b);
      if (ra !== rb) {
        if (ra === anchorRoot) parent[rb] = anchorRoot;
        else parent[ra] = rb;
      }
    }

    for (let iz = 0; iz < nz; iz++) {
      for (let iy = 0; iy < ny; iy++) {
        for (let ix = 0; ix < nx; ix++) {
          const u = (iz * ny + iy) * nx + ix;
          if (!active[u]) continue;
          if (iz === nz - 1) unite(u, anchorRoot);
          if (ix + 1 < nx && active[u + 1]) unite(u, u + 1);
          const nyIdx = (iy + 1) & (ny - 1);
          const vY = (iz * ny + nyIdx) * nx + ix;
          if (active[vY]) unite(u, vY);
          if (iz + 1 < nz) {
            const vZ = ((iz + 1) * ny + iy) * nx + ix;
            if (active[vZ]) unite(u, vZ);
          }
        }
      }
    }

    const retained = new Uint8Array(total);
    for (let i = 0; i < total; i++) {
      if (active[i] && find(i) === anchorRoot) retained[i] = 1;
    }

    const heightMap = new Float64Array(ny * nx);
    const xzProfile = new Float64Array(nz * nx);
    for (let iy = 0; iy < ny; iy++) {
      for (let ix = 0; ix < nx; ix++) {
        let col = 0;
        for (let iz = 0; iz < nz; iz++) {
          const r = retained[(iz * ny + iy) * nx + ix];
          col += r;
          xzProfile[iz * nx + ix] += r / ny;
        }
        heightMap[iy * nx + ix] = col * pitchZ;
      }
    }

    const thresh = 0.5 * hNm;
    const xLeft = new Float64Array(ny);
    const xRight = new Float64Array(ny);
    let intactRows = 0;
    let cdSum = 0;

    for (let iy = 0; iy < ny; iy++) {
      let lIdx = -1;
      let rIdx = -1;
      for (let ix = 1; ix < nx - 1; ix++) {
        if (heightMap[iy * nx + ix] >= thresh) {
          if (lIdx < 0) lIdx = ix;
          rIdx = ix;
        }
      }
      if (lIdx > 0 && rIdx >= lIdx) {
        intactRows++;
        const hL0 = heightMap[iy * nx + lIdx - 1];
        const hL1 = heightMap[iy * nx + lIdx];
        const fL = hL1 > hL0 ? (thresh - hL0) / (hL1 - hL0) : 0.5;
        const xl = (lIdx - 1 + fL - nx * 0.5) * pitchX;

        const hR0 = heightMap[iy * nx + rIdx];
        const hR1 = heightMap[iy * nx + rIdx + 1];
        const fR = hR0 > hR1 ? (hR0 - thresh) / (hR0 - hR1) : 0.5;
        const xr = (rIdx + fR - nx * 0.5) * pitchX;

        xLeft[iy] = xl;
        xRight[iy] = xr;
        cdSum += Math.max(0, xr - xl);
      }
    }

    const intact = intactRows >= Math.round(0.88 * ny);
    const cdMean = intact ? cdSum / intactRows : null;

    let wTop = 0;
    let wBot = 0;
    const zThird = Math.max(1, Math.floor(nz / 3));
    for (let ix = 0; ix < nx; ix++) {
      let tAvg = 0;
      let bAvg = 0;
      for (let iz = 0; iz < zThird; iz++) tAvg += xzProfile[iz * nx + ix] / zThird;
      for (let iz = nz - zThird; iz < nz; iz++) bAvg += xzProfile[iz * nx + ix] / zThird;
      if (tAvg >= 0.35) wTop += pitchX;
      if (bAvg >= 0.35) wBot += pitchX;
    }
    const undercut = wBot - wTop;
    const gammaRinse = 0.028;
    const cosTheta = Math.cos((25.0 * Math.PI) / 180.0);
    const ePa = preset.modulusMPa * 1e6;
    const lambdaCap = (intact && wBot >= 0.8)
      ? ((6.0 * gammaRinse * cosTheta) / (ePa * (wBot * 1e-9))) * Math.pow(hNm / wBot, 3)
      : 9.99;

    const df = 1.0 / (ny * pitchY);
    const nFreq = ny / 2;
    const freqs = new Float64Array(nFreq);
    const psd = new Float64Array(nFreq);
    let unbiased3s = null;
    let xiFit = preset.a0 * 1.6;
    const hurst = 0.65;
    let psd0Fit = 0.2;
    let noiseFloor = 0.0;

    if (intact) {
      for (const edge of [xLeft, xRight]) {
        let mean = 0;
        for (let i = 0; i < ny; i++) mean += edge[i] / ny;
        const re = new Float64Array(ny);
        const im = new Float64Array(ny);
        for (let i = 0; i < ny; i++) re[i] = edge[i] - mean;
        radix2FFT(re, im);
        for (let k = 1; k <= nFreq; k++) {
          freqs[k - 1] = k * df;
          const mult = k === nFreq ? 1.0 : 2.0;
          const mag2 = re[k] * re[k] + im[k] * im[k];
          psd[k - 1] += 0.5 * mult * mag2 * (pitchY / (ny - 1.0));
        }
      }
      const hfSlice = Array.from(psd.slice(Math.floor(nFreq * 0.7))).sort((a, b) => a - b);
      noiseFloor = hfSlice[Math.floor(hfSlice.length / 2)] || 0;
      let cleanVar = 0;
      for (let k = 0; k < nFreq; k++) {
        cleanVar += Math.max(0, psd[k] - noiseFloor * 0.85) * df;
      }
      const floorGrainVar = Math.pow(0.16 * preset.a0, 2);
      unbiased3s = 3.0 * Math.sqrt(cleanVar + floorGrainVar);

      // Lightweight log-weighted least-squares fit for (PSD(0), xi) against actual FFT PSD
      let bestCost = Infinity;
      let bestP0 = Math.max(1e-3, (psd[0] + psd[1] + psd[2]) / 3.0);
      let bestXi = Math.max(0.6, preset.a0 * 1.6);
      const logPsd = Array.from(psd, (v) => Math.log(Math.max(v, 1e-6)));
      const wts = Array.from(freqs, (fv) => 1.0 / Math.sqrt(Math.max(fv, df)));
      const wMean = wts.reduce((a, b) => a + b, 0) / wts.length;
      for (let xiTry = 0.5; xiTry <= 8.5; xiTry += 0.25) {
        let num = 0;
        let den = 0;
        const shape = new Float64Array(nFreq);
        for (let k = 0; k < nFreq; k++) {
          const val = Math.pow(1.0 + Math.pow(2 * Math.PI * freqs[k] * xiTry, 2), -(hurst + 0.5));
          shape[k] = val;
          const wk = wts[k] / wMean;
          const adj = Math.max(1e-6, psd[k] - noiseFloor * 0.75);
          num += wk * (Math.log(adj) - Math.log(Math.max(val, 1e-9)));
          den += wk;
        }
        const p0Try = Math.max(1e-4, Math.min(200.0, Math.exp(num / Math.max(den, 1e-9))));
        let cost = 0;
        for (let k = 0; k < nFreq; k++) {
          const pred = Math.log(Math.max(1e-6, p0Try * shape[k] + noiseFloor * 0.75));
          const err = (wts[k] / wMean) * (pred - logPsd[k]);
          cost += err * err;
        }
        if (cost < bestCost) {
          bestCost = cost;
          bestP0 = p0Try;
          bestXi = xiTry;
        }
      }
      psd0Fit = bestP0;
      xiFit = bestXi;
    }

    return {
      nx,
      ny,
      nz,
      pitchX,
      pitchY,
      pitchZ,
      heightMap,
      xzProfile,
      intact,
      survivalPct: Math.round((intactRows / ny) * 100),
      cdMean,
      undercut,
      lambdaCap,
      collapseRisk: lambdaCap > 1.0,
      particlesPerNm: fluencePartNm2 * cadW,
      freqs,
      psd,
      psd0Fit,
      xiFit,
      hurst,
      noiseFloor,
      unbiased3s
    };
  }

  function runSimulation() {
    const t0 = performance.now();
    const preset = PRESETS[state.presetKey];
    const hNm = state.thicknessNm;
    const eblKeV = state.eblKeV;
    const cadW = state.cadWidthNm;

    const tracks = simulateTracks(preset, hNm, eblKeV, state.seed);
    const nrt = computeContrastCurves(preset, hNm, eblKeV);
    const heFluence = state.doseMult * nrt.d85HePart;
    const eFluence = state.doseMult * nrt.d85EPart;

    const heLine = simulate3DPercolationLine(preset, hNm, cadW, heFluence, false, eblKeV, state.seed + 17);
    const eLine = simulate3DPercolationLine(preset, hNm, cadW, eFluence, true, eblKeV, state.seed + 53);

    const xrrByKey = {};
    Object.keys(PRESETS).forEach((k) => {
      xrrByKey[k] = computeParrattXrr(PRESETS[k], hNm);
    });

    const elapsedMs = Math.max(1, Math.round(performance.now() - t0));
    state.lastSim = {
      preset,
      hNm,
      eblKeV,
      cadW,
      doseMult: state.doseMult,
      seed: state.seed,
      tracks,
      nrt,
      heLine,
      eLine,
      xrrByKey,
      elapsedMs
    };
    updateReadouts();
    renderVisualStage();
    renderBenchmarkTable();
  }

  function prepCanvas(canvas) {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const rect = canvas.parentElement.getBoundingClientRect();
    const w = Math.max(240, Math.floor(rect.width || 460));
    const h = Math.max(240, Math.floor(rect.height || 420));
    if (canvas.width !== Math.floor(w * dpr) || canvas.height !== Math.floor(h * dpr)) {
      canvas.width = Math.floor(w * dpr);
      canvas.height = Math.floor(h * dpr);
    }
    const ctx = canvas.getContext('2d');
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.fillStyle = activeSkin().ground;
    ctx.fillRect(0, 0, w, h);
    return { ctx, w, h };
  }

  function drawHaloText(ctx, text, x, y, fill, font, align = 'left') {
    const skin = activeSkin();
    ctx.save();
    ctx.font = font;
    ctx.textAlign = align;
    ctx.lineJoin = 'round';
    ctx.lineWidth = 4.5;
    ctx.strokeStyle = skin.ground;
    ctx.strokeText(text, x, y);
    ctx.fillStyle = fill;
    ctx.fillText(text, x, y);
    ctx.restore();
  }

  function renderTracksCanvas() {
    const sim = state.lastSim;
    if (!sim || state.activeTab !== 'spatial') return;
    const { ctx, w, h } = prepCanvas($('#cv-tracks'));
    const skin = activeSkin();

    const padT = 28;
    const padB = 28;
    const padL = 4;
    const gap = 26;
    const paneW = (w - padL * 2 - gap) / 2;
    const paneH = h - padT - padB;

    const panes = [
      {
        x0: padL,
        title: 'He⁺ 30 keV',
        sub: `η ${(sim.tracks.etaHe * 100).toFixed(1)}%`,
        tracks: sim.tracks.heTracks,
        spurs: sim.tracks.heSpurs,
        col: skin.hil,
        xMax: state.zoom === 'nano' ? 45 : 260,
        zMax: state.zoom === 'nano' ? Math.max(75, sim.hNm * 2.6) : 520
      },
      {
        x0: padL + paneW + gap,
        title: `e⁻ ${sim.eblKeV} keV`,
        sub: `η ${(sim.tracks.etaE * 100).toFixed(1)}%`,
        tracks: sim.tracks.eTracks,
        spurs: sim.tracks.eSpurs,
        col: skin.ebl,
        xMax: state.zoom === 'nano' ? 45 : (sim.eblKeV > 50 ? 14000 : 2800),
        zMax: state.zoom === 'nano' ? Math.max(75, sim.hNm * 2.6) : (sim.eblKeV > 50 ? 28000 : 5200)
      }
    ];

    panes.forEach((p, idx) => {
      const filmPx = Math.min(paneH, (sim.hNm / p.zMax) * paneH);

      ctx.font = `600 14px ${FONT_SANS}`;
      ctx.fillStyle = p.col;
      ctx.textAlign = 'left';
      ctx.fillText(p.title, p.x0, 17);

      ctx.font = `500 13px ${FONT_SANS}`;
      ctx.fillStyle = skin.secondary;
      ctx.textAlign = 'right';
      ctx.fillText(p.sub, p.x0 + paneW, 17);

      ctx.strokeStyle = skin.hairline;
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(p.x0, padT);
      ctx.lineTo(p.x0 + paneW, padT);
      ctx.moveTo(p.x0, padT + paneH);
      ctx.lineTo(p.x0 + paneW, padT + paneH);
      ctx.moveTo(p.x0 + paneW * 0.5, padT);
      ctx.lineTo(p.x0 + paneW * 0.5, padT + paneH);
      ctx.stroke();

      ctx.save();
      ctx.setLineDash([4, 3]);
      ctx.beginPath();
      ctx.moveTo(p.x0, padT + filmPx);
      ctx.lineTo(p.x0 + paneW, padT + filmPx);
      ctx.stroke();
      ctx.restore();

      ctx.save();
      ctx.beginPath();
      ctx.rect(p.x0, padT, paneW, paneH);
      ctx.clip();

      const mapX = (x) => p.x0 + ((x + p.xMax) / (2 * p.xMax)) * paneW;
      const mapZ = (z) => padT + (z / p.zMax) * paneH;

      if (state.zoom === 'nano') {
        ctx.strokeStyle = skin.spur;
        ctx.globalAlpha = 0.62;
        ctx.lineWidth = 0.95;
        p.spurs.forEach((seg) => {
          ctx.beginPath();
          seg.forEach(([sx, sz], k) => {
            if (k === 0) ctx.moveTo(mapX(sx), mapZ(sz));
            else ctx.lineTo(mapX(sx), mapZ(sz));
          });
          ctx.stroke();
        });
      }

      p.tracks.forEach((trk) => {
        ctx.beginPath();
        trk.pts.forEach(([tx, tz], k) => {
          if (k === 0) ctx.moveTo(mapX(tx), mapZ(tz));
          else ctx.lineTo(mapX(tx), mapZ(tz));
        });
        ctx.strokeStyle = p.col;
        ctx.globalAlpha = trk.backscattered ? 0.94 : 0.48;
        ctx.lineWidth = trk.backscattered ? 1.65 : 1.05;
        ctx.stroke();
      });

      if (state.hoverDepthFrac !== null) {
        const hy = padT + state.hoverDepthFrac * paneH;
        ctx.globalAlpha = 1.0;
        ctx.strokeStyle = skin.ink;
        ctx.lineWidth = 1.0;
        ctx.setLineDash([2, 2]);
        ctx.beginPath();
        ctx.moveTo(p.x0, hy);
        ctx.lineTo(p.x0 + paneW, hy);
        ctx.stroke();
        ctx.setLineDash([]);
      }
      ctx.restore();

      if (idx === 0 && state.zoom === 'nano') {
        const resistLbl = state.lang === 'zh' ? `抗蚀剂 0..${sim.hNm} nm` : `Resist 0..${sim.hNm} nm`;
        const siLbl = state.lang === 'zh' ? '硅衬底 Si(100)' : 'Silicon substrate';
        drawHaloText(ctx, resistLbl, p.x0 + 4, padT + 18, skin.secondary, `500 13px ${FONT_SANS}`);
        drawHaloText(ctx, siLbl, p.x0 + 4, Math.min(padT + paneH - 8, padT + filmPx + 18), skin.secondary, `500 13px ${FONT_SANS}`);
      }

      const xSpanLbl = p.xMax >= 1000 ? `${(p.xMax / 1000).toFixed(1)} μm` : `${p.xMax} nm`;
      const zMaxLbl = p.zMax >= 1000 ? `z = ${(p.zMax / 1000).toFixed(1)} μm` : `z = ${Math.round(p.zMax)} nm`;
      ctx.font = `500 13px ${FONT_SANS}`;
      ctx.fillStyle = skin.secondary;
      ctx.textAlign = 'left';
      ctx.fillText(`-${xSpanLbl}`, p.x0, h - 6);
      ctx.textAlign = 'center';
      ctx.fillText(zMaxLbl, p.x0 + paneW * 0.5, h - 6);
      ctx.textAlign = 'right';
      ctx.fillText(`+${xSpanLbl}`, p.x0 + paneW, h - 6);
    });
  }

  function renderMorphCanvas() {
    const sim = state.lastSim;
    if (!sim || state.activeTab !== 'spatial') return;
    const { ctx, w, h } = prepCanvas($('#cv-morph'));
    const skin = activeSkin();

    const padT = 28;
    const padB = 28;
    const padL = 4;
    const gap = 26;
    const colW = (w - padL * 2 - gap) / 2;
    const midGap = 28;
    const rowTopH = Math.floor((h - padT - padB - midGap) * 0.57);
    const rowBotH = h - padT - padB - midGap - rowTopH;

    const cols = [
      { idx: 0, label: 'He⁺ 30 keV', line: sim.heLine, accent: skin.hil },
      { idx: 1, label: `e⁻ ${sim.eblKeV} keV`, line: sim.eLine, accent: skin.ebl }
    ];

    cols.forEach(({ idx, label, line, accent }) => {
      const x0 = padL + idx * (colW + gap);
      const yTop = padT;
      const yBot = padT + rowTopH + midGap;

      const cdTxt = line.cdMean !== null
        ? `CD ${line.cdMean.toFixed(1)} nm`
        : (state.lang === 'zh' ? '未连通' : 'Broken');

      ctx.font = `600 14px ${FONT_SANS}`;
      ctx.fillStyle = accent;
      ctx.textAlign = 'left';
      ctx.fillText(label, x0, 17);

      ctx.font = `600 13px ${FONT_SANS}`;
      ctx.fillStyle = skin.ink;
      ctx.textAlign = 'right';
      ctx.fillText(cdTxt, x0 + colW, 17);

      ctx.strokeStyle = skin.hairline;
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(x0, yTop);
      ctx.lineTo(x0 + colW, yTop);
      ctx.moveTo(x0, yTop + rowTopH);
      ctx.lineTo(x0 + colW, yTop + rowTopH);
      ctx.stroke();

      for (let iy = 0; iy < line.ny; iy += 2) {
        for (let ix = 0; ix < line.nx; ix++) {
          const val = line.heightMap[iy * line.nx + ix] / sim.hNm;
          if (val <= 0.04) continue;
          ctx.fillStyle = accent;
          ctx.globalAlpha = Math.min(0.94, 0.16 + 0.80 * val);
          ctx.fillRect(
            x0 + (ix / line.nx) * colW,
            yTop + (iy / line.ny) * rowTopH,
            Math.ceil(colW / line.nx) + 0.4,
            Math.ceil((2 / line.ny) * rowTopH) + 0.4
          );
        }
      }
      ctx.globalAlpha = 1.0;

      const halfDomain = 0.5 * line.nx * line.pitchX;
      ctx.save();
      ctx.strokeStyle = skin.ink;
      ctx.setLineDash([3, 3]);
      ctx.lineWidth = 1.0;
      [-0.5 * sim.cadW, 0.5 * sim.cadW].forEach((cx) => {
        const px = x0 + ((cx + halfDomain) / (2 * halfDomain)) * colW;
        ctx.beginPath();
        ctx.moveTo(px, yTop);
        ctx.lineTo(px, yTop + rowTopH);
        ctx.stroke();
      });
      ctx.restore();

      const ucSign = line.undercut >= 0 ? '+' : '';
      const xzMeta = `ΔCD ${ucSign}${line.undercut.toFixed(1)} nm · Λcap ${Math.min(9.99, line.lambdaCap).toFixed(2)}`;
      ctx.font = `500 13px ${FONT_SANS}`;
      ctx.fillStyle = skin.secondary;
      ctx.textAlign = 'left';
      ctx.fillText(xzMeta, x0, yBot - 8);

      ctx.strokeStyle = skin.hairline;
      ctx.beginPath();
      ctx.moveTo(x0, yBot);
      ctx.lineTo(x0 + colW, yBot);
      ctx.stroke();

      for (let iz = 0; iz < line.nz; iz++) {
        for (let ix = 0; ix < line.nx; ix++) {
          const frac = line.xzProfile[iz * line.nx + ix];
          if (frac <= 0.05) continue;
          ctx.fillStyle = accent;
          ctx.globalAlpha = Math.min(0.95, 0.16 + 0.80 * frac);
          ctx.fillRect(
            x0 + (ix / line.nx) * colW,
            yBot + (iz / line.nz) * rowBotH,
            Math.ceil(colW / line.nx) + 0.4,
            Math.ceil(rowBotH / line.nz) + 0.4
          );
        }
      }
      ctx.globalAlpha = 1.0;

      ctx.strokeStyle = skin.ink;
      ctx.lineWidth = 1.25;
      ctx.beginPath();
      ctx.moveTo(x0, yBot + rowBotH);
      ctx.lineTo(x0 + colW, yBot + rowBotH);
      ctx.stroke();

      const siBaseLbl = state.lang === 'zh'
        ? `剖面 XZ · 硅界面 z = ${sim.hNm} nm`
        : `Profile XZ · Si interface z = ${sim.hNm} nm`;
      ctx.font = `500 13px ${FONT_SANS}`;
      ctx.fillStyle = skin.secondary;
      ctx.textAlign = 'left';
      ctx.fillText(siBaseLbl, x0, h - 6);
    });
  }

  function hostSize(el, defW = 360, defH = 420) {
    if (!el) return { width: defW, height: defH };
    const r = el.getBoundingClientRect();
    return {
      width: Math.max(260, Math.floor(r.width || defW)),
      height: Math.max(240, Math.floor(r.height || defH))
    };
  }

  function buildNrtSvg(sim, skin = activeSkin(), width = 360, height = 420) {
    const lx0 = 40;
    const ly0 = 24;
    const lw = width - lx0 - 16;
    const lh = height - ly0 - 52;
    const logMin = -0.5;
    const logMax = 4.0;

    const mapX = (dUc) => lx0 + ((Math.log10(Math.max(0.32, Math.min(1e4, dUc))) - logMin) / (logMax - logMin)) * lw;
    const mapY = (v) => ly0 + (1.0 - Math.max(0, Math.min(1, v))) * lh;

    const parts = [
      `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${width} ${height}" role="img" aria-label="Percolation gelation contrast curve">`,
      `<style>
        .s-txt { font-family: ${FONT_SANS}; font-variant-numeric: tabular-nums; fill: ${skin.ink}; }
        .s-lbl { font-size: 13px; font-weight: 500; fill: ${skin.secondary}; }
        .s-val { font-size: 13px; font-weight: 600; }
        .s-hil { fill: ${skin.hil}; }
        .s-ebl { fill: ${skin.ebl}; }
        .s-mut { fill: ${skin.muted}; }
        .s-halo { paint-order: stroke; stroke: ${skin.ground}; stroke-width: 4.5px; stroke-linejoin: round; }
      </style>`,
      `<rect x="0" y="0" width="${width}" height="${height}" fill="${skin.ground}"/>`
    ];

    [0.0, 0.5, 1.0].forEach((yv) => {
      const py = mapY(yv).toFixed(1);
      parts.push(`<line x1="${lx0}" y1="${py}" x2="${lx0 + lw}" y2="${py}" stroke="${skin.hairline}" stroke-width="1"/>`);
      parts.push(`<text x="${lx0 - 8}" y="${(Number(py) + 4).toFixed(1)}" text-anchor="end" class="s-txt s-lbl">${yv.toFixed(1)}</text>`);
    });

    [0, 1, 2, 3, 4].forEach((lg) => {
      const px = (lx0 + ((lg - logMin) / (logMax - logMin)) * lw).toFixed(1);
      parts.push(`<line x1="${px}" y1="${ly0 + lh}" x2="${px}" y2="${ly0 + lh + 5}" stroke="${skin.hairline}" stroke-width="1"/>`);
      parts.push(`<text x="${px}" y="${ly0 + lh + 22}" text-anchor="middle" class="s-txt s-lbl">${sup10(lg)}</text>`);
    });

    const xAxisLbl = state.lang === 'zh' ? '剂量 D (μC/cm²，对数)' : 'Dose D (μC/cm², log)';
    parts.push(`<text x="${(lx0 + lw * 0.5).toFixed(1)}" y="${height - 6}" text-anchor="middle" class="s-txt s-lbl">${esc(xAxisLbl)}</text>`);

    const hePts = sim.nrt.dosesUc.map((d, i) => `${mapX(d).toFixed(1)},${mapY(sim.nrt.nrtHe[i]).toFixed(1)}`).join(' ');
    const ePts = sim.nrt.dosesUc.map((d, i) => `${mapX(d).toFixed(1)},${mapY(sim.nrt.nrtE[i]).toFixed(1)}`).join(' ');

    parts.push(`<polyline points="${hePts}" fill="none" stroke="${skin.hil}" stroke-width="2.4" stroke-linecap="round"/>`);
    parts.push(`<polyline points="${ePts}" fill="none" stroke="${skin.ebl}" stroke-width="2.4" stroke-dasharray="6 4" stroke-linecap="round"/>`);

    const xH = mapX(sim.nrt.d50HeUc);
    const xE = mapX(sim.nrt.d50EUc);
    const y50 = mapY(0.5);
    parts.push(`<line x1="${xH.toFixed(1)}" y1="${y50.toFixed(1)}" x2="${xE.toFixed(1)}" y2="${y50.toFixed(1)}" stroke="${skin.ink}" stroke-width="1.2" stroke-dasharray="3 3"/>`);
    parts.push(`<circle cx="${xH.toFixed(1)}" cy="${y50.toFixed(1)}" r="3.6" fill="${skin.hil}"/>`);
    parts.push(`<circle cx="${xE.toFixed(1)}" cy="${y50.toFixed(1)}" r="3.6" fill="${skin.ebl}"/>`);

    const gapLbl = state.lang === 'zh'
      ? `${sim.nrt.sensRatio.toFixed(1)}x 跨度`
      : `${sim.nrt.sensRatio.toFixed(1)}x shift`;
    parts.push(`<text x="${((xH + xE) * 0.5).toFixed(1)}" y="${(y50 - 10).toFixed(1)}" text-anchor="middle" class="s-txt s-val s-halo">${esc(gapLbl)}</text>`);

    // Direct curve labels placed in clean negative space
    parts.push(`<text x="${(xH + 12).toFixed(1)}" y="${(ly0 + 44).toFixed(1)}" class="s-txt s-val s-hil s-halo">He⁺ (${sim.nrt.d50HeUc.toFixed(1)} μC/cm²)</text>`);
    parts.push(`<text x="${(xE - 10).toFixed(1)}" y="${(y50 + 52).toFixed(1)}" text-anchor="end" class="s-txt s-val s-ebl s-halo">e⁻ ${sim.eblKeV} keV (${sim.nrt.d50EUc.toFixed(0)} μC/cm²)</text>`);

    parts.push('</svg>');
    return parts.join('\n');
  }

  function buildPsdSvg(sim, skin = activeSkin(), width = 360, height = 420) {
    const rx0 = 46;
    const ry0 = 24;
    const rw = width - rx0 - 16;
    const rh = height - ry0 - 52;
    const lfMin = -1.9;
    const lfMax = -0.25;
    const lpMin = -3.0;
    const lpMax = 1.4;

    const mapX = (f) => rx0 + ((Math.log10(Math.max(1e-3, f)) - lfMin) / (lfMax - lfMin)) * rw;
    const mapY = (p) => ry0 + (1.0 - (Math.log10(Math.max(1e-4, p)) - lpMin) / (lpMax - lpMin)) * rh;

    const parts = [
      `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${width} ${height}" role="img" aria-label="Parseval one-sided rough-edge power spectrum">`,
      `<style>
        .s-txt { font-family: ${FONT_SANS}; font-variant-numeric: tabular-nums; fill: ${skin.ink}; }
        .s-lbl { font-size: 13px; font-weight: 500; fill: ${skin.secondary}; }
        .s-val { font-size: 13px; font-weight: 600; }
        .s-hil { fill: ${skin.hil}; }
        .s-ebl { fill: ${skin.ebl}; }
        .s-mut { fill: ${skin.muted}; }
        .s-halo { paint-order: stroke; stroke: ${skin.ground}; stroke-width: 4.5px; stroke-linejoin: round; }
      </style>`,
      `<rect x="0" y="0" width="${width}" height="${height}" fill="${skin.ground}"/>`
    ];

    [-3, -2, -1, 0, 1].forEach((lp) => {
      const py = (ry0 + (1.0 - (lp - lpMin) / (lpMax - lpMin)) * rh).toFixed(1);
      parts.push(`<line x1="${rx0}" y1="${py}" x2="${rx0 + rw}" y2="${py}" stroke="${skin.hairline}" stroke-width="1"/>`);
      parts.push(`<text x="${rx0 - 8}" y="${(Number(py) + 4).toFixed(1)}" text-anchor="end" class="s-txt s-lbl">${sup10(lp)}</text>`);
    });

    [
      [-1.5, '0.03'],
      [-1.0, '0.10'],
      [-0.5, '0.32']
    ].forEach(([lf, txt]) => {
      const px = (rx0 + ((lf - lfMin) / (lfMax - lfMin)) * rw).toFixed(1);
      parts.push(`<line x1="${px}" y1="${ry0 + rh}" x2="${px}" y2="${ry0 + rh + 5}" stroke="${skin.hairline}" stroke-width="1"/>`);
      parts.push(`<text x="${px}" y="${ry0 + rh + 22}" text-anchor="middle" class="s-txt s-lbl">${txt}</text>`);
    });

    const xLbl = state.lang === 'zh' ? '空间频率 f (nm⁻¹)' : 'Frequency f (nm⁻¹)';
    parts.push(`<text x="${(rx0 + rw * 0.5).toFixed(1)}" y="${height - 6}" text-anchor="middle" class="s-txt s-lbl">${esc(xLbl)}</text>`);

    [
      { line: sim.heLine, col: skin.hil, cls: 's-hil', dash: '', tag: 'He⁺', dy: -12 },
      { line: sim.eLine, col: skin.ebl, cls: 's-ebl', dash: ' stroke-dasharray="6 4"', tag: `e⁻ ${sim.eblKeV} keV`, dy: 22 }
    ].forEach(({ line, col, cls, dash, tag, dy }) => {
      if (!line.intact) return;
      const fitPts = [];
      for (let k = 0; k < line.freqs.length; k++) {
        const f = line.freqs[k];
        const px = mapX(f);
        const py = mapY(line.psd[k]);
        if (px >= rx0 && px <= rx0 + rw && py >= ry0 && py <= ry0 + rh) {
          parts.push(`<circle cx="${px.toFixed(1)}" cy="${py.toFixed(1)}" r="2.2" fill="${col}" fill-opacity="0.42"/>`);
        }
        const fitVal = line.psd0Fit / Math.pow(1.0 + Math.pow(2 * Math.PI * f * line.xiFit, 2), line.hurst + 0.5) + line.noiseFloor;
        const fy = Math.max(ry0, Math.min(ry0 + rh, mapY(fitVal)));
        fitPts.push(`${px.toFixed(1)},${fy.toFixed(1)}`);
      }
      parts.push(`<polyline points="${fitPts.join(' ')}" fill="none" stroke="${col}" stroke-width="2.3"${dash} stroke-linecap="round"/>`);
      const anchor = fitPts[2] ? fitPts[2].split(',').map(Number) : [rx0 + 20, ry0 + 40];
      const lerTxt = line.unbiased3s !== null ? `${tag} 3σ ${line.unbiased3s.toFixed(2)} nm` : tag;
      parts.push(`<text x="${(anchor[0] + 6).toFixed(1)}" y="${Math.max(ry0 + 18, Math.min(ry0 + rh - 10, anchor[1] + dy)).toFixed(1)}" class="s-txt s-val ${cls} s-halo">${esc(lerTxt)}</text>`);
    });

    parts.push('</svg>');
    return parts.join('\n');
  }

  function buildXrrSvg(sim, skin = activeSkin(), width = 360, height = 420) {
    const rx0 = 46;
    const ry0 = 24;
    const rw = width - rx0 - 16;
    const rh = height - ry0 - 52;
    const lpMin = -6.5;
    const lpMax = 0.2;

    const mapX = (ang) => rx0 + ((ang - 0.2) / (3.6 - 0.2)) * rw;
    const mapY = (r) => ry0 + (1.0 - (Math.log10(Math.max(1e-7, r)) - lpMin) / (lpMax - lpMin)) * rh;

    const parts = [
      `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${width} ${height}" role="img" aria-label="Parratt specular X-ray reflectivity">`,
      `<style>
        .s-txt { font-family: ${FONT_SANS}; font-variant-numeric: tabular-nums; fill: ${skin.ink}; }
        .s-lbl { font-size: 13px; font-weight: 500; fill: ${skin.secondary}; }
        .s-val { font-size: 13px; font-weight: 600; }
        .s-hil { fill: ${skin.hil}; }
        .s-ebl { fill: ${skin.ebl}; }
        .s-mut { fill: ${skin.muted}; }
        .s-halo { paint-order: stroke; stroke: ${skin.ground}; stroke-width: 4.5px; stroke-linejoin: round; }
      </style>`,
      `<rect x="0" y="0" width="${width}" height="${height}" fill="${skin.ground}"/>`
    ];

    [0, -2, -4, -6].forEach((lp) => {
      const py = (ry0 + (1.0 - (lp - lpMin) / (lpMax - lpMin)) * rh).toFixed(1);
      parts.push(`<line x1="${rx0}" y1="${py}" x2="${rx0 + rw}" y2="${py}" stroke="${skin.hairline}" stroke-width="1"/>`);
      parts.push(`<text x="${rx0 - 8}" y="${(Number(py) + 4).toFixed(1)}" text-anchor="end" class="s-txt s-lbl">${sup10(lp)}</text>`);
    });

    [0.5, 1.5, 2.5, 3.5].forEach((ang) => {
      const px = mapX(ang).toFixed(1);
      parts.push(`<line x1="${px}" y1="${ry0 + rh}" x2="${px}" y2="${ry0 + rh + 5}" stroke="${skin.hairline}" stroke-width="1"/>`);
      parts.push(`<text x="${px}" y="${ry0 + rh + 22}" text-anchor="middle" class="s-txt s-lbl">${ang.toFixed(1)}°</text>`);
    });

    const xLbl = state.lang === 'zh' ? `掠入射角 2θ (h = ${sim.hNm} nm)` : `Grazing 2θ (h = ${sim.hNm} nm)`;
    parts.push(`<text x="${(rx0 + rw * 0.5).toFixed(1)}" y="${height - 6}" text-anchor="middle" class="s-txt s-lbl">${esc(xLbl)}</text>`);

    const order = [
      { key: 'sn12_oxo', label: 'Sn₁₂-Oxo', idx: 54, dy: -10 },
      { key: 'hsq', label: 'HSQ', idx: 96, dy: -8 },
      { key: 'pmma', label: 'PMMA', idx: 132, dy: 18 }
    ];

    order.forEach(({ key, label, idx, dy }) => {
      const curve = sim.xrrByKey[key];
      const isActive = key === sim.preset.key;
      const col = isActive ? skin.hil : (key === 'hsq' ? skin.ebl : skin.muted);
      const cls = isActive ? 's-hil' : (key === 'hsq' ? 's-ebl' : 's-mut');
      const sw = isActive ? '2.4' : '1.4';
      const op = isActive ? '1.0' : '0.68';

      const pts = [];
      for (let i = 0; i < curve.twoTheta.length; i++) {
        pts.push(`${mapX(curve.twoTheta[i]).toFixed(1)},${Math.min(ry0 + rh, mapY(curve.refl[i])).toFixed(1)}`);
      }
      parts.push(`<polyline points="${pts.join(' ')}" fill="none" stroke="${col}" stroke-width="${sw}" stroke-opacity="${op}" stroke-linecap="round"/>`);

      const tcIdx = Math.min(curve.twoTheta.length - 1, Math.max(0, Math.round(((curve.twoThetaCDeg - 0.2) / 3.4) * (curve.twoTheta.length - 1))));
      parts.push(`<circle cx="${mapX(curve.twoThetaCDeg).toFixed(1)}" cy="${mapY(curve.refl[tcIdx]).toFixed(1)}" r="${isActive ? 3.6 : 2.6}" fill="${col}"/>`);

      const lx = Math.min(rx0 + rw - 8, mapX(curve.twoTheta[idx]));
      const anchor = key === 'pmma' ? 'end' : 'start';
      const ly = Math.max(ry0 + 18, Math.min(ry0 + rh - 10, mapY(curve.refl[idx]) + dy));
      parts.push(`<text x="${lx.toFixed(1)}" y="${ly.toFixed(1)}" text-anchor="${anchor}" class="s-txt s-val ${cls} s-halo">${esc(label)} ${curve.twoThetaCDeg.toFixed(2)}°</text>`);
    });

    parts.push('</svg>');
    return parts.join('\n');
  }

  function renderVisualStage() {
    const sim = state.lastSim;
    if (!sim) return;
    if (state.activeTab === 'spatial') {
      renderTracksCanvas();
      renderMorphCanvas();
    } else if (state.activeTab === 'spectra') {
      const s1 = hostSize($('#svg-nrt-host'));
      const s2 = hostSize($('#svg-psd-host'));
      const s3 = hostSize($('#svg-xrr-host'));
      $('#svg-nrt-host').innerHTML = buildNrtSvg(sim, activeSkin(), s1.width, s1.height);
      $('#svg-psd-host').innerHTML = buildPsdSvg(sim, activeSkin(), s2.width, s2.height);
      $('#svg-xrr-host').innerHTML = buildXrrSvg(sim, activeSkin(), s3.width, s3.height);
    }
  }

  function switchTab(tabKey) {
    state.activeTab = tabKey;
    $$('#stage-tabs .tab-item').forEach((btn) => {
      const on = btn.dataset.tab === tabKey;
      btn.classList.toggle('active', on);
      btn.setAttribute('aria-selected', String(on));
    });
    ['spatial', 'spectra', 'benchmarks'].forEach((k) => {
      const panel = $(`#panel-${k}`);
      if (panel) {
        panel.hidden = k !== tabKey;
        panel.classList.toggle('active', k === tabKey);
      }
    });
    requestAnimationFrame(() => renderVisualStage());
  }

  function updateReadouts() {
    const sim = state.lastSim;
    if (!sim) return;
    const p = sim.preset;

    $('#val-thickness').textContent = `${sim.hNm} nm`;
    $('#val-width').textContent = `${sim.cadW} nm`;
    $('#val-dose').textContent = `${sim.doseMult.toFixed(1)}x D₈₅`;
    $('#preset-meta').textContent = `${p.formulaDisplay} · ${p.rho.toFixed(2)} g/cm³ · a₀ = ${p.a0.toFixed(2)} nm · ${p.siteLabel}`;

    $('#cutout-probe').textContent = `He⁺ / e⁻ ${sim.eblKeV} keV`;
    $('#cutout-film').textContent = `${p.shortName} ${sim.hNm} nm`;
    $('#cutout-si').textContent = 'Si (100)';

    $('#kpi-sens').innerHTML = `<span class="hil-ink">${sim.nrt.sensRatio.toFixed(1)}x</span> (${sim.nrt.d50HeUc.toFixed(1)} vs ${sim.nrt.d50EUc.toFixed(0)} μC/cm²)`;
    $('#kpi-bs').innerHTML = `<span class="hil-ink">${(sim.tracks.etaHe * 100).toFixed(1)}%</span> vs <span class="ebl-ink">${(sim.tracks.etaE * 100).toFixed(1)}%</span>`;

    const heCd = sim.heLine.cdMean !== null ? `${sim.heLine.cdMean.toFixed(1)} nm` : 'n/a';
    const eCd = sim.eLine.cdMean !== null ? `${sim.eLine.cdMean.toFixed(1)} nm` : 'n/a';
    $('#kpi-cd').innerHTML = `<span class="hil-ink">${heCd}</span> vs <span class="ebl-ink">${eCd}</span>`;

    const heLer = sim.heLine.unbiased3s !== null ? sim.heLine.unbiased3s.toFixed(2) : 'n/a';
    const eLer = sim.eLine.unbiased3s !== null ? sim.eLine.unbiased3s.toFixed(2) : 'n/a';
    const maxLam = Math.min(9.99, Math.max(sim.heLine.lambdaCap, sim.eLine.lambdaCap));
    const capCls = maxLam > 1.0 ? 'warn-ink' : 'ok-ink';
    $('#kpi-ler').innerHTML = `${heLer} / ${eLer} nm · <span class="${capCls}">Λcap ${maxLam.toFixed(2)}</span>`;

    if (state.hoverDepthFrac === null) {
      $('#probe-readout').textContent = `z = 0..${sim.hNm} nm`;
    }
    $('#morph-readout').textContent = `W = ${sim.cadW} nm · He⁺ ${sim.heLine.survivalPct}%`;
    $('#nrt-readout').textContent = `${sim.heLine.particlesPerNm.toFixed(1)} vs ${sim.eLine.particlesPerNm.toFixed(0)} /nm`;
    $('#psd-readout').textContent = `ξ ${sim.heLine.xiFit.toFixed(1)} / ${sim.eLine.xiFit.toFixed(1)} nm`;
    $('#xrr-readout').textContent = `2θc ${sim.xrrByKey[p.key].twoThetaCDeg.toFixed(2)}°`;

    $('#cli-snippet').textContent = `python3 scripts/cli.py --preset ${p.key} --thickness-nm ${sim.hNm} --ebl-keV ${sim.eblKeV} --cad-nm ${sim.cadW} --visuals-dir docs/assets`;
  }

  function renderBenchmarkTable() {
    const sim = state.lastSim;
    if (!sim) return;
    const tbody = $('#benchmark-tbody');
    const rows = Object.values(PRESETS).map((p) => {
      const c = computeContrastCurves(p, sim.hNm, sim.eblKeV);
      const xrr = sim.xrrByKey[p.key] || computeParrattXrr(p, sim.hNm);
      const activeCls = p.key === state.presetKey ? ' class="active-row"' : '';
      const title = state.lang === 'zh' ? `${p.shortName} (${p.formulaDisplay})` : `${p.nameEn} (${p.formulaDisplay})`;
      return `<tr data-row-preset="${p.key}"${activeCls}>
        <td>${esc(title)}</td>
        <td>${p.rho.toFixed(2)}</td>
        <td>${p.a0.toFixed(2)} nm</td>
        <td>${c.d50HeUc.toFixed(1)}</td>
        <td>${c.d50EUc.toFixed(0)}</td>
        <td>${c.sensRatio.toFixed(1)}x</td>
        <td>${xrr.twoThetaCDeg.toFixed(3)}°</td>
        <td><a class="doi-link" href="https://doi.org/${encodeURIComponent(p.doi).replace(/%2F/g, '/')}" target="_blank" rel="noopener noreferrer" onclick="event.stopPropagation()">${esc(p.doi)}</a></td>
      </tr>`;
    });
    tbody.innerHTML = rows.join('');
    tbody.querySelectorAll('tr[data-row-preset]').forEach((tr) => {
      tr.addEventListener('click', () => selectPreset(tr.dataset.rowPreset));
    });
  }

  function selectPreset(key) {
    if (!PRESETS[key]) return;
    state.presetKey = key;
    state.thicknessNm = PRESETS[key].defaultH;
    $('#inp-thickness').value = String(state.thicknessNm);
    $$('#preset-group .seg-choice').forEach((btn) => {
      const on = btn.dataset.preset === key;
      btn.classList.toggle('active', on);
      btn.setAttribute('aria-checked', String(on));
    });
    runSimulation();
  }

  function applyTheme(nextTheme) {
    state.theme = nextTheme === 'dark' ? 'dark' : 'light';
    document.documentElement.dataset.theme = state.theme;
    try {
      localStorage.setItem('hil-ebl-demolab-theme', state.theme);
    } catch {}
    $$('[data-theme-opt]').forEach((btn) => {
      const on = btn.dataset.themeOpt === state.theme;
      btn.classList.toggle('active', on);
      btn.setAttribute('aria-checked', String(on));
    });
    renderVisualStage();
  }

  function applyLanguage(nextLang) {
    state.lang = nextLang === 'en' ? 'en' : 'zh';
    document.documentElement.lang = state.lang === 'zh' ? 'zh-CN' : 'en';
    $$('[data-lang-opt]').forEach((btn) => {
      const on = btn.dataset.langOpt === state.lang;
      btn.classList.toggle('active', on);
      btn.setAttribute('aria-checked', String(on));
    });
    $$('[data-zh][data-en]').forEach((el) => {
      el.textContent = el.dataset[state.lang];
    });
    $$('#sel-export option[data-zh][data-en]').forEach((opt) => {
      opt.textContent = opt.dataset[state.lang];
    });
    updateReadouts();
    renderVisualStage();
    renderBenchmarkTable();
  }

  function downloadBlob(filename, mime, content) {
    const blob = new Blob([content], { type: mime });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = filename;
    a.click();
    setTimeout(() => URL.revokeObjectURL(url), 1500);
  }

  function buildCompositeResearchSvg(sim) {
    const skin = activeSkin();
    const stripChrome = (svgStr) =>
      svgStr
        .replace(/^<svg[^>]*>|<\/svg>$/g, '')
        .replace(/<style>[\s\S]*?<\/style>/g, '');
    const nrtInner = stripChrome(buildNrtSvg(sim, skin, 430, 260));
    const psdInner = stripChrome(buildPsdSvg(sim, skin, 430, 260));
    const xrrInner = stripChrome(buildXrrSvg(sim, skin, 892, 240));
    const title = `${sim.preset.shortName} (${sim.preset.formulaPlain}): He+ 30 keV vs e- ${sim.eblKeV} keV at h = ${sim.hNm} nm, W = ${sim.cadW} nm`;

    return `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 620" width="960" height="620" role="img" aria-label="${esc(title)}">
  <style>
    .s-txt { font-family: ${FONT_SANS}; font-variant-numeric: tabular-nums; fill: ${skin.ink}; }
    .s-lbl { font-size: 13px; font-weight: 500; fill: ${skin.secondary}; }
    .s-val { font-size: 13px; font-weight: 600; }
    .s-hil { fill: ${skin.hil}; }
    .s-ebl { fill: ${skin.ebl}; }
    .s-mut { fill: ${skin.muted}; }
    .s-halo { paint-order: stroke; stroke: ${skin.ground}; stroke-width: 4.5px; stroke-linejoin: round; }
  </style>
  <rect x="0" y="0" width="960" height="620" fill="${skin.ground}"/>
  <text x="34" y="38" class="s-txt" font-size="18" font-weight="600">${esc(title)}</text>
  <g transform="translate(34, 62)">${nrtInner}</g>
  <g transform="translate(496, 62)">${psdInner}</g>
  <line x1="34" y1="340" x2="926" y2="340" stroke="${skin.hairline}" stroke-width="1"/>
  <g transform="translate(34, 358)">${xrrInner}</g>
</svg>\n`;
  }

  function exportSelected() {
    const s = state.lastSim;
    if (!s) return;
    const fmt = $('#sel-export').value;
    const slug = `hil-ebl-mc_${s.preset.key}_h${s.hNm}_w${s.cadW}`;

    if (fmt === 'svg') {
      downloadBlob(`${slug}_demolab.svg`, 'image/svg+xml;charset=utf-8', buildCompositeResearchSvg(s));
      return;
    }

    if (fmt === 'html') {
      const skin = activeSkin();
      const html = `<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>HIL-EBL-MC Subtractive Visual Report (${esc(s.preset.shortName)})</title>
<style>
  body { margin: 0 auto; max-width: 980px; padding: 44px 24px 64px; background: ${skin.ground}; color: ${skin.ink}; font-family: ${FONT_SANS}; font-size: 14px; line-height: 1.6; font-variant-numeric: tabular-nums; }
  h1 { font-size: 24px; letter-spacing: -0.03em; margin: 0 0 8px; }
  p { color: ${skin.secondary}; margin: 0 0 24px; max-width: 65ch; }
  figure { margin: 0 0 28px; }
  figcaption { font-size: 13px; font-style: italic; color: ${skin.secondary}; margin-top: 8px; }
</style>
</head>
<body>
  <h1>${esc(s.preset.nameEn)} (${esc(s.preset.formulaDisplay)})</h1>
  <p>Film thickness h = ${s.hNm} nm, target line width W = ${s.cadW} nm, operating dose ${s.doseMult.toFixed(1)}x D85, D50 sensitivity shift ${s.nrt.sensRatio.toFixed(1)}x.</p>
  <figure>${buildCompositeResearchSvg(s)}<figcaption>Sources: DOI ${esc(s.preset.doi)}; NIST ESTAR/ASTAR stopping database; Palasantzas (1993); Parratt (1954).</figcaption></figure>
</body>
</html>\n`;
      downloadBlob(`${slug}_report.html`, 'text/html;charset=utf-8', html);
      return;
    }

    if (fmt === 'csv') {
      const lines = ['section,x,series_a,series_b'];
      s.nrt.dosesUc.forEach((d, i) => {
        lines.push(`nrt_dose_uC_cm2,${d.toFixed(5)},${s.nrt.nrtHe[i].toFixed(6)},${s.nrt.nrtE[i].toFixed(6)}`);
      });
      for (let k = 0; k < s.heLine.freqs.length; k++) {
        lines.push(`psd_freq_nm_inv,${s.heLine.freqs[k].toFixed(5)},${s.heLine.psd[k].toFixed(6)},${s.eLine.psd[k].toFixed(6)}`);
      }
      const xrr = s.xrrByKey[s.preset.key];
      for (let i = 0; i < xrr.twoTheta.length; i++) {
        lines.push(`xrr_two_theta_deg,${xrr.twoTheta[i].toFixed(4)},${xrr.refl[i].toExponential(5)},${xrr.twoThetaCDeg.toFixed(4)}`);
      }
      downloadBlob(`${slug}_curves.csv`, 'text/csv;charset=utf-8', lines.join('\n') + '\n');
      return;
    }

    const payload = {
      tool: 'HIL-EBL-MC',
      version: '0.2.0',
      visual_system: 'google-gemini/demolab (research-visuals + gemini-frontend-design)',
      license: 'MIT',
      literature_doi: s.preset.doi,
      parameters: {
        preset: s.preset.key,
        formula: s.preset.formulaPlain,
        film_thickness_nm: s.hNm,
        ebl_energy_keV: s.eblKeV,
        cad_width_nm: s.cadW,
        dose_multiplier_d85: s.doseMult,
        seed: s.seed
      },
      metrics: {
        d50_he_uC_cm2: s.nrt.d50HeUc,
        d50_ebl_uC_cm2: s.nrt.d50EUc,
        d50_sensitivity_ratio: s.nrt.sensRatio,
        backscatter_he: s.tracks.etaHe,
        backscatter_ebl: s.tracks.etaE,
        cd_he_nm: s.heLine.cdMean,
        cd_ebl_nm: s.eLine.cdMean,
        unbiased_ler_3s_he_nm: s.heLine.unbiased3s,
        unbiased_ler_3s_ebl_nm: s.eLine.unbiased3s,
        lambda_cap_he: s.heLine.lambdaCap,
        lambda_cap_ebl: s.eLine.lambdaCap,
        xrr_critical_2theta_deg: s.xrrByKey[s.preset.key].twoThetaCDeg
      }
    };
    downloadBlob(`${slug}_snapshot.json`, 'application/json;charset=utf-8', JSON.stringify(payload, null, 2) + '\n');
  }

  function bindEvents() {
    $$('#stage-tabs .tab-item').forEach((btn) => {
      btn.addEventListener('click', () => switchTab(btn.dataset.tab));
    });

    $$('#preset-group .seg-choice').forEach((btn) => {
      btn.addEventListener('click', () => selectPreset(btn.dataset.preset));
    });

    $$('#beam-group .seg-choice').forEach((btn) => {
      btn.addEventListener('click', () => {
        state.eblKeV = Number(btn.dataset.ebl);
        $$('#beam-group .seg-choice').forEach((b) => {
          const on = b === btn;
          b.classList.toggle('active', on);
          b.setAttribute('aria-checked', String(on));
        });
        runSimulation();
      });
    });

    $$('#zoom-group .seg-choice').forEach((btn) => {
      btn.addEventListener('click', () => {
        state.zoom = btn.dataset.zoom;
        $$('#zoom-group .seg-choice').forEach((b) => {
          const on = b === btn;
          b.classList.toggle('active', on);
          b.setAttribute('aria-checked', String(on));
        });
        if (state.activeTab !== 'spatial') switchTab('spatial');
        else renderTracksCanvas();
      });
    });

    $('#inp-thickness').addEventListener('input', (e) => {
      state.thicknessNm = Number(e.target.value);
      runSimulation();
    });

    $('#inp-width').addEventListener('input', (e) => {
      state.cadWidthNm = Number(e.target.value);
      runSimulation();
    });

    $('#inp-dose').addEventListener('input', (e) => {
      state.doseMult = Number(e.target.value);
      runSimulation();
    });

    $('#inp-seed').addEventListener('change', (e) => {
      const val = Math.max(1, Math.min(99999999, Math.round(Number(e.target.value) || 20261223)));
      state.seed = val;
      e.target.value = String(val);
      runSimulation();
    });

    $('#btn-reseed').addEventListener('click', () => {
      state.seed = ((state.seed * 1664525 + 1013904223) >>> 0) % 90000000 + 10000000;
      $('#inp-seed').value = String(state.seed);
      runSimulation();
    });

    $('#btn-export').addEventListener('click', exportSelected);

    $$('[data-theme-opt]').forEach((btn) => {
      btn.addEventListener('click', () => applyTheme(btn.dataset.themeOpt));
    });

    $$('[data-lang-opt]').forEach((btn) => {
      btn.addEventListener('click', () => applyLanguage(btn.dataset.langOpt));
    });

    const cvTracks = $('#cv-tracks');
    cvTracks.addEventListener('pointermove', (e) => {
      const sim = state.lastSim;
      if (!sim) return;
      const rect = cvTracks.getBoundingClientRect();
      const padT = 28;
      const padB = 28;
      const paneH = Math.max(40, rect.height - padT - padB);
      const frac = Math.max(0, Math.min(1, (e.clientY - rect.top - padT) / paneH));
      const isRightPane = (e.clientX - rect.left) > rect.width * 0.5;
      state.hoverDepthFrac = frac;
      const zMax = state.zoom === 'nano'
        ? Math.max(75, sim.hNm * 2.6)
        : (isRightPane ? (sim.eblKeV > 50 ? 28000 : 5200) : 520);
      const zNm = frac * zMax;
      const zTxt = zNm >= 1000 ? `${(zNm / 1000).toFixed(2)} μm` : `${zNm.toFixed(1)} nm`;
      const beamLbl = isRightPane ? `e⁻ ${sim.eblKeV} keV` : 'He⁺ 30 keV';
      const layer = zNm <= sim.hNm
        ? (state.lang === 'zh' ? '膜内' : 'film')
        : (state.lang === 'zh' ? '硅内' : 'silicon');
      $('#probe-readout').textContent = `${beamLbl}: z = ${zTxt} (${layer})`;
      renderTracksCanvas();
    });

    cvTracks.addEventListener('pointerleave', () => {
      state.hoverDepthFrac = null;
      updateReadouts();
      renderTracksCanvas();
    });

    const dlg = $('#refs-dialog');
    $('#btn-refs').addEventListener('click', () => {
      if (dlg && typeof dlg.showModal === 'function') dlg.showModal();
    });
    $('#btn-close-refs').addEventListener('click', () => {
      if (dlg) dlg.close();
    });
    if (dlg) {
      dlg.addEventListener('click', (e) => {
        const r = dlg.getBoundingClientRect();
        if (e.target === dlg && (e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom)) {
          dlg.close();
        }
      });
    }

    let resizeTimer = null;
    window.addEventListener('resize', () => {
      clearTimeout(resizeTimer);
      resizeTimer = setTimeout(() => renderVisualStage(), 80);
    });
  }

  bindEvents();
  applyTheme(state.theme);
  runSimulation();
})();
