function StatusBadge({ status, label }) {
  return (
    <span className={`status-badge ${status}`} role="status" aria-live="polite">
      {label}
    </span>
  );
}

export default StatusBadge;
