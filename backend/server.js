const express = require('express');
const cors = require('cors');
const multer = require('multer');
const axios = require('axios');
const fs = require('fs');
const FormData = require('form-data');
const exceljs = require('exceljs');

const app = express();
const port = 8000;

// Use CORS to allow requests from your React app (http://localhost:3000)
app.use(cors({ origin: 'http://localhost:3000' }));
app.use(express.json());

// Set up Multer for file uploads
const upload = multer({ dest: 'uploads/' });

// Flask API endpoint
const FLASK_API_URL = 'http://127.0.0.1:5000/predict';

app.post('/api/upload', upload.single('file'), async (req, res) => {
  if (!req.file) {
    return res.status(400).send('No file uploaded.');
  }

  const filePath = req.file.path;
  console.log(`File received: ${req.file.originalname}, saved to ${filePath}`);

  try {
    // Create form data to send to Flask
    const formData = new FormData();
    formData.append('file', fs.createReadStream(filePath), req.file.originalname);

    // Make request to Flask API
    console.log('Sending file to Flask API...');
    const response = await axios.post(FLASK_API_URL, formData, {
      headers: {
        ...formData.getHeaders(),
      },
    });

    // Flask sends back JSON data
    const predictions = response.data;
    console.log('Received predictions from Flask.');

    // --- Create a new Excel file with the predictions ---
    const workbook = new exceljs.Workbook();
    const worksheet = workbook.addWorksheet('Predictions');

    // Define columns (must match the keys in the JSON response)
    worksheet.columns = [
      { header: 'End_User_ID', key: 'End_User_ID', width: 15 },
      { header: 'Customer_ID', key: 'Customer_ID', width: 15 },
      { header: 'Predicted_Status_Code', key: 'Predicted_Status_Code', width: 20 },
      { header: 'Prediction_Probability_Won_Qualified', key: 'Prediction_Probability_Won_Qualified', width: 35, style: { numFmt: '0.00%' } },
    ];

    // Add rows from the JSON data
    worksheet.addRows(predictions);

    // Set response headers for file download
    res.setHeader(
      'Content-Type',
      'application/vnd.openxmlformats-officedocument.spreadsheetml.sheet'
    );
    res.setHeader(
      'Content-Disposition',
      'attachment; filename="predictions.xlsx"'
    );

    // Write the workbook to the response
    await workbook.xlsx.write(res);
    console.log('Excel file sent to user.');
    res.end();

  } catch (error) {
    let errorMessage = 'Error processing file.';
    if (error.response && error.response.data) {
        // Get error from Flask if available
        errorMessage = error.response.data.error || 'Flask API error';
    } else if (error.message) {
        errorMessage = error.message;
    }
    console.error('Error in /api/upload:', errorMessage);
    res.status(500).json({ error: errorMessage });
  } finally {
    // Clean up the uploaded file from the server
    fs.unlink(filePath, (err) => {
      if (err) console.error(`Error deleting temp file: ${err.message}`);
      else console.log(`Deleted temp file: ${filePath}`);
    });
  }
});

app.listen(port, () => {
  console.log(`Node.js backend listening at http://localhost:${port}`);
});