import { useState } from "react";

import DatasetListCard from "./DatasetListCard.jsx";
import DatasetUploadCard from "./DatasetUploadCard.jsx";

function DatasetManagementSection() {
  const [refreshToken, setRefreshToken] = useState(0);

  function handleUploadSuccess() {
    setRefreshToken((prev) => prev + 1);
  }

  return (
    <>
      <DatasetUploadCard onUploadSuccess={handleUploadSuccess} />
      <DatasetListCard refreshToken={refreshToken} />
    </>
  );
}

export default DatasetManagementSection;
