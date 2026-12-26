function resolveMetric(item, frame, isCenter, mode) {
  const effectiveMode = mode ?? (typeof state !== "undefined" ? state.mode : undefined);
  const isExternalMode = effectiveMode === "live" || effectiveMode === "cache";
  const dateLen = Array.isArray(DATES) ? DATES.length : 0;
  const rawIdx = typeof state !== "undefined" ? Number(state.idx ?? 0) : 0;
  const di = dateLen > 0 ? Math.max(0, Math.min(dateLen - 1, rawIdx)) : 0;
  const horizonKey = typeof state !== "undefined" ? state.horizon : undefined;

  const toNumOrNull = (v) => {
    if (v === null || v === undefined || v === "") return null;
    const n = Number(v);
    return Number.isFinite(n) ? n : null;
  };

  const normalizeFlags = (rawFlags, lagBdays) => {
    const flags = Array.isArray(rawFlags) ? [...rawFlags] : [];
    if (lagBdays > 0 && !flags.includes("STALE")) {
      flags.push("STALE");
    }
    return flags;
  };

  if (isCenter) {
    const bm = frame?.benchmark;
    const h = typeof pickHorizon === "function"
      ? pickHorizon(bm?.horizons, horizonKey)
      : null;

    if (bm && h) {
      const lagBdays = toNumOrNull(bm.lag_bdays) ?? 0;
      return {
        isMissing: false,
        rs: 0,
        ret: toNumOrNull(h.ret),
        vol: toNumOrNull(h.vol_ratio),
        flags: normalizeFlags(bm.flags, lagBdays),
        signal: h.signal || "NONE",
        asOf: bm.as_of || frame?.date || "-",
        lagBdays,
        th: CENTER_DEF.th,
        name: bm.name || CENTER_DEF.name
      };
    }

    if (isExternalMode) {
      return {
        isMissing: true,
        rs: 0,
        ret: null,
        vol: null,
        flags: ["MISSING"],
        signal: "NONE",
        asOf: frame?.date || "-",
        lagBdays: 0,
        th: CENTER_DEF.th,
        name: CENTER_DEF.name
      };
    }

    const fb = typeof pseudoHorizonEntry === "function"
      ? pseudoHorizonEntry(CENTER_DEF, di, horizonKey, true)
      : {};
    return {
      isMissing: false,
      ...fb,
      ret: toNumOrNull(fb?.ret),
      vol: toNumOrNull(fb?.vol_ratio ?? fb?.vol),
      asOf: frame?.date || DATES?.[di] || "-",
      lagBdays: 0,
      th: CENTER_DEF.th,
      name: CENTER_DEF.name
    };
  }

  const tiles = Array.isArray(frame?.tiles) ? frame.tiles : [];
  const found = tiles.find((t) => t?.ticker === item?.ticker);
  const h = typeof pickHorizon === "function"
    ? pickHorizon(found?.horizons, horizonKey)
    : null;

  if (found && h) {
    const lagBdays = toNumOrNull(found.lag_bdays) ?? 0;
    return {
      isMissing: false,
      rs: toNumOrNull(h.rs),
      ret: toNumOrNull(h.ret),
      vol: toNumOrNull(h.vol_ratio),
      flags: normalizeFlags(found.flags, lagBdays),
      signal: h.signal || "NONE",
      asOf: found.as_of || frame?.date || "-",
      lagBdays,
      corr: toNumOrNull(found.corr ?? item?.corr),
      th: toNumOrNull(found.th ?? item?.th),
      src: found.src || item?.src,
      name: found.name || item?.name
    };
  }

  if (isExternalMode) {
    return {
      isMissing: true,
      rs: null,
      ret: null,
      vol: null,
      flags: ["MISSING"],
      signal: "NONE",
      asOf: frame?.date || "-",
      lagBdays: 0,
      corr: toNumOrNull(item?.corr),
      th: toNumOrNull(item?.th),
      src: item?.src,
      name: item?.name
    };
  }

  const fb = typeof pseudoHorizonEntry === "function"
    ? pseudoHorizonEntry(item, di, horizonKey)
    : {};
  return {
    isMissing: false,
    ...fb,
    rs: toNumOrNull(fb?.rs),
    ret: toNumOrNull(fb?.ret),
    vol: toNumOrNull(fb?.vol_ratio ?? fb?.vol),
    asOf: frame?.date || DATES?.[di] || "-",
    lagBdays: 0,
    corr: toNumOrNull(item?.corr),
    th: toNumOrNull(item?.th),
    src: item?.src,
    name: item?.name
  };
}
